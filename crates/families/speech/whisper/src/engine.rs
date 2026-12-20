//! Whisper as an Astronomical `TranscriptionEngine`: decodes WAV input,
//! resamples to 16 kHz mono, runs 30-second log-Mel + encoder + decoder windows
//! (with `astro_decoder_state_cache`) one chunk per worker-loop step on MLX,
//! and decodes the resulting tokens to text.

use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;

use memory_policy::live_memory_limit::{LiveMemoryLimitEngine, LiveMemoryLimitRefusal};
use memory_policy::telemetry::{MlxMemoryLimitAdjustment, MlxMemoryTelemetry};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use speech::speech_engine::SpeechMemoryEngine;
use speech::speech_models::checkpoint_tensors::{CheckpointTensors, float32_resident_weight_bytes};
use speech::speech_models::speech_memory::{
    SpeechMemoryAccount, update_speech_engine_memory_limit,
};
use speech::speech_models::speech_model_error::SpeechModelError;
use speech::transcription_engine::{
    TranscriptionEngine, TranscriptionEngineLoadResult, TranscriptionEngineOutput,
    TranscriptionEngineStep, TranscriptionFamily,
};
use tokenizers::Tokenizer;
use transcription_contract::{
    TranscriptionFailure, TranscriptionRequest, decode_wav_to_mono_f32, resample_mono_to_16khz,
};

use crate::audio_encoder::WhisperAudioEncoder;
use crate::configuration::{
    WHISPER_TOKENIZER_FILE_NAME, WHISPER_WEIGHTS_FILE_NAME, WhisperConfiguration,
};
use crate::mel_spectrogram::{WHISPER_CHUNK_SAMPLES, WhisperMelFrontend};
use crate::text_decoder::WhisperTextDecoder;

/// RMS threshold (~-80 dBFS) below which a 30-second window is pure digital
/// silence. Whisper's `begin_suppress_tokens` forbids emitting `<|endoftext|>`
/// on step 0, which otherwise forces hallucinations ("Thank you.", "you") on
/// muted or empty recordings.
const SILENT_CHUNK_RMS_THRESHOLD: f32 = 1e-4;
/// Search window at the end of a 30-second chunk (2 seconds at 16 kHz) for a
/// natural low-energy pause so multi-chunk recordings avoid mid-word splits.
const CHUNK_BOUNDARY_SEARCH_SAMPLES: usize = 32_000;
const CHUNK_BOUNDARY_FRAME_SAMPLES: usize = 320;
const WHISPER_WORKING_MEMORY_HEADROOM_BYTES: u64 = 128 * 1024 * 1024;

/// Family registration marker used by the worker family table to construct Whisper engines.
pub struct WhisperTranscriptionFamily;

impl TranscriptionFamily for WhisperTranscriptionFamily {
    fn build_engine(
        model_id: String,
        model_directory: PathBuf,
        effective_mlx_memory_ceiling_bytes: usize,
        mlx_buffer_cache_limit_bytes: usize,
    ) -> Box<dyn TranscriptionEngine> {
        Box::new(WhisperTranscriptionEngine::new(
            model_id,
            model_directory,
            effective_mlx_memory_ceiling_bytes,
            mlx_buffer_cache_limit_bytes,
        ))
    }
}

struct ActiveWhisperTranscription {
    started_at: Instant,
    duration_seconds: f64,
    samples_16khz: Vec<f32>,
    chunk_ranges: Vec<Range<usize>>,
    next_chunk_index: usize,
    resolved_language: Option<String>,
    prompt_prefix_tokens: Vec<u32>,
    chunk_texts: Vec<String>,
}

struct LoadedWhisper {
    runtime: MlxRuntime,
    config: WhisperConfiguration,
    mel_frontend: WhisperMelFrontend,
    encoder: WhisperAudioEncoder,
    decoder: WhisperTextDecoder,
    tokenizer: Tokenizer,
    resident_weight_bytes: u64,
    memory_account: SpeechMemoryAccount,
    active_transcription: Option<ActiveWhisperTranscription>,
}

/// Direct-MLX speech recognition engine for HuggingFace Whisper checkpoints.
pub struct WhisperTranscriptionEngine {
    model_id: String,
    model_directory: PathBuf,
    effective_mlx_memory_ceiling_bytes: usize,
    mlx_buffer_cache_limit_bytes: usize,
    loaded: Option<LoadedWhisper>,
}

impl WhisperTranscriptionEngine {
    #[must_use]
    pub fn new(
        model_id: String,
        model_directory: PathBuf,
        effective_mlx_memory_ceiling_bytes: usize,
        mlx_buffer_cache_limit_bytes: usize,
    ) -> Self {
        Self {
            model_id,
            model_directory,
            effective_mlx_memory_ceiling_bytes,
            mlx_buffer_cache_limit_bytes,
            loaded: None,
        }
    }
}

impl LiveMemoryLimitEngine for WhisperTranscriptionEngine {
    fn update_mlx_memory_limit(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
    ) -> Result<MlxMemoryLimitAdjustment, LiveMemoryLimitRefusal> {
        let loaded = self
            .loaded
            .as_mut()
            .map(|loaded| (&mut loaded.runtime, &mut loaded.memory_account));
        update_speech_engine_memory_limit(
            loaded,
            &mut self.effective_mlx_memory_ceiling_bytes,
            &mut self.mlx_buffer_cache_limit_bytes,
            requested_mlx_memory_ceiling_bytes,
        )
    }
}

impl TranscriptionEngine for WhisperTranscriptionEngine {
    fn load(&mut self) -> Result<TranscriptionEngineLoadResult, TranscriptionFailure> {
        let memory_limits = MlxMemoryLimits::new(
            self.effective_mlx_memory_ceiling_bytes,
            self.mlx_buffer_cache_limit_bytes,
        )
        .map_err(|error| TranscriptionFailure::fatal_execution(error.to_string()))?;
        let runtime = MlxRuntime::initialize_or_adopt_active_limits(memory_limits)
            .map_err(|error| TranscriptionFailure::fatal_execution(error.to_string()))?;
        let config = WhisperConfiguration::load_from_directory(&self.model_directory)
            .map_err(map_model_error)?;
        let weights_path = self.model_directory.join(WHISPER_WEIGHTS_FILE_NAME);
        let safetensors = open_portable_safetensors(&runtime, &weights_path)?;
        let checkpoint = CheckpointTensors {
            runtime: &runtime,
            tensors: &safetensors,
        };
        let mel_frontend =
            WhisperMelFrontend::build(&runtime, config.num_mel_bins).map_err(map_model_error)?;
        let encoder = WhisperAudioEncoder::load(&checkpoint, &config).map_err(map_model_error)?;
        let decoder = WhisperTextDecoder::load(&checkpoint, &config).map_err(map_model_error)?;
        let tokenizer_path = self.model_directory.join(WHISPER_TOKENIZER_FILE_NAME);
        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|error| {
            // Omit the local filesystem path so API-visible load errors stay portable.
            TranscriptionFailure::fatal_execution(format!(
                "could not load {WHISPER_TOKENIZER_FILE_NAME}: {error}"
            ))
        })?;
        let resident_bytes = float32_resident_weight_bytes(&weights_path);
        let memory_account = SpeechMemoryAccount::new(
            runtime.memory_limits().active_memory_limit_bytes() as u64,
            resident_bytes,
        );
        let is_multilingual = config.is_multilingual;
        self.loaded = Some(LoadedWhisper {
            runtime,
            config,
            mel_frontend,
            encoder,
            decoder,
            tokenizer,
            resident_weight_bytes: resident_bytes,
            memory_account,
            active_transcription: None,
        });
        Ok(TranscriptionEngineLoadResult {
            model_id: self.model_id.clone(),
            is_multilingual,
        })
    }

    fn start_transcription(
        &mut self,
        transcription_request: &TranscriptionRequest,
    ) -> Result<(), TranscriptionFailure> {
        let started_at = Instant::now();
        let decoded_audio = decode_wav_to_mono_f32(&transcription_request.audio_bytes)
            .map_err(|error| TranscriptionFailure::invalid_request(error.to_string()))?;
        let loaded = self.loaded.as_mut().ok_or_else(|| {
            TranscriptionFailure::fatal_execution("Whisper model has not been loaded yet")
        })?;
        // Validate language upfront so unsupported language hints fail even on
        // silent audio and English-only models normalize to `"en"`.
        let resolved_language = loaded
            .config
            .resolve_requested_language(transcription_request.language.as_deref())
            .map_err(map_model_error)?;
        let prompt_prefix_tokens = build_prompt_prefix_tokens(
            &loaded.tokenizer,
            &loaded.config,
            transcription_request.prompt.as_deref(),
        );
        let samples_16khz =
            resample_mono_to_16khz(&decoded_audio.samples, decoded_audio.sample_rate_hertz);
        let chunk_ranges = plan_low_energy_chunk_ranges(&samples_16khz);
        loaded.active_transcription = Some(ActiveWhisperTranscription {
            started_at,
            duration_seconds: decoded_audio.duration_seconds,
            samples_16khz,
            chunk_ranges,
            next_chunk_index: 0,
            resolved_language,
            prompt_prefix_tokens,
            chunk_texts: Vec::new(),
        });
        Ok(())
    }

    fn advance_transcription(&mut self) -> Result<TranscriptionEngineStep, TranscriptionFailure> {
        let loaded = self.loaded.as_mut().ok_or_else(|| {
            TranscriptionFailure::fatal_execution("Whisper model has not been loaded yet")
        })?;
        let mut active = loaded.active_transcription.take().ok_or_else(|| {
            TranscriptionFailure::fatal_execution("no active Whisper transcription to advance")
        })?;
        let chunk_outcome =
            if let Some(chunk_range) = active.chunk_ranges.get(active.next_chunk_index) {
                let range = chunk_range.clone();
                active.next_chunk_index += 1;
                transcribe_single_chunk(loaded, &mut active, range)
            } else {
                Ok(())
            };
        if let Err(chunk_error) = chunk_outcome {
            loaded
                .memory_account
                .clean_up_after_request(&loaded.runtime);
            return Err(chunk_error);
        }
        if active.next_chunk_index < active.chunk_ranges.len() {
            loaded.active_transcription = Some(active);
            return Ok(TranscriptionEngineStep::InProgress);
        }
        loaded
            .memory_account
            .clean_up_after_request(&loaded.runtime);
        Ok(TranscriptionEngineStep::Completed(
            TranscriptionEngineOutput {
                text: active.chunk_texts.join(" "),
                detected_language: active.resolved_language,
                duration_seconds: active.duration_seconds,
                elapsed_millis: active.started_at.elapsed().as_millis() as u64,
            },
        ))
    }

    fn cancel_transcription(&mut self) {
        if let Some(loaded) = self.loaded.as_mut() {
            loaded.active_transcription = None;
            loaded
                .memory_account
                .clean_up_after_request(&loaded.runtime);
        }
    }
}

impl SpeechMemoryEngine for WhisperTranscriptionEngine {
    fn minimum_mlx_memory_ceiling_bytes(&self) -> u64 {
        let resident_bytes = self.loaded.as_ref().map_or_else(
            || float32_resident_weight_bytes(&self.model_directory.join(WHISPER_WEIGHTS_FILE_NAME)),
            |loaded| loaded.resident_weight_bytes,
        );
        resident_bytes
            .saturating_add(WHISPER_WORKING_MEMORY_HEADROOM_BYTES)
            .max(1)
    }

    fn take_post_cleanup_memory_telemetry(&mut self) -> Option<MlxMemoryTelemetry> {
        self.loaded
            .as_mut()
            .and_then(|loaded| loaded.memory_account.take_post_cleanup_memory_telemetry())
    }

    fn collect_mlx_memory_telemetry(&self) -> Option<MlxMemoryTelemetry> {
        self.loaded
            .as_ref()
            .and_then(|loaded| loaded.memory_account.observe(&loaded.runtime))
    }
}

fn transcribe_single_chunk(
    loaded: &LoadedWhisper,
    active: &mut ActiveWhisperTranscription,
    chunk_range: Range<usize>,
) -> Result<(), TranscriptionFailure> {
    let audio_chunk = &active.samples_16khz[chunk_range];
    if is_silent_audio_chunk(audio_chunk) {
        return Ok(());
    }
    let mel_features = loaded
        .mel_frontend
        .log_mel_spectrogram(&loaded.runtime, audio_chunk)
        .map_err(map_model_error)?;
    let encoder_states = loaded
        .encoder
        .encode(&loaded.runtime, &mel_features)
        .map_err(map_model_error)?;
    // Apply the user prompt on the first spoken chunk only, matching Whisper's
    // `initial_prompt` semantics.
    let prompt_tokens = if active.chunk_texts.is_empty() {
        active.prompt_prefix_tokens.as_slice()
    } else {
        &[]
    };
    let (token_ids, detected_language) = loaded
        .decoder
        .decode_greedy(
            &loaded.runtime,
            &loaded.config,
            &encoder_states,
            active.resolved_language.as_deref(),
            prompt_tokens,
        )
        .map_err(map_model_error)?;
    if active.resolved_language.is_none() {
        active.resolved_language = detected_language;
    }
    let decoded_chunk = loaded.tokenizer.decode(&token_ids, true).map_err(|error| {
        TranscriptionFailure::fatal_execution(format!("could not decode Whisper tokens: {error}"))
    })?;
    let trimmed_chunk = decoded_chunk.trim();
    if !trimmed_chunk.is_empty() {
        active.chunk_texts.push(trimmed_chunk.to_owned());
    }
    Ok(())
}

/// Encodes an optional OpenAI `prompt` as `[<|startofprev|>, ...tokens]` when
/// the checkpoint tokenizer defines `<|startofprev|>` and target budget allows.
fn build_prompt_prefix_tokens(
    tokenizer: &Tokenizer,
    config: &WhisperConfiguration,
    prompt: Option<&str>,
) -> Vec<u32> {
    let Some(prompt_text) = prompt.map(str::trim).filter(|text| !text.is_empty()) else {
        return Vec::new();
    };
    let Some(start_of_prev_id) = tokenizer.token_to_id("<|startofprev|>") else {
        return Vec::new();
    };
    let Ok(encoding) = tokenizer.encode(prompt_text, false) else {
        return Vec::new();
    };
    // Reserve at least half the decoder context for spoken output plus control tokens.
    let max_prompt_tokens = (config.max_target_positions / 2).saturating_sub(8);
    if max_prompt_tokens == 0 || encoding.get_ids().is_empty() {
        return Vec::new();
    }
    let mut prefix = Vec::with_capacity(1 + encoding.get_ids().len().min(max_prompt_tokens));
    prefix.push(start_of_prev_id);
    prefix.extend(encoding.get_ids().iter().copied().take(max_prompt_tokens));
    prefix
}

/// Splits 16 kHz audio into <=30-second windows, choosing the lowest-energy
/// 20 ms frame within the final 2 seconds of each full window so long audio
/// breaks on pauses instead of cutting mid-word.
pub(crate) fn plan_low_energy_chunk_ranges(samples_16khz: &[f32]) -> Vec<Range<usize>> {
    if samples_16khz.is_empty() {
        return Vec::new();
    }
    let mut ranges = Vec::new();
    let mut chunk_start = 0usize;
    while chunk_start < samples_16khz.len() {
        let max_end = (chunk_start + WHISPER_CHUNK_SAMPLES).min(samples_16khz.len());
        if max_end == samples_16khz.len() {
            ranges.push(chunk_start..max_end);
            break;
        }
        let search_start = max_end.saturating_sub(CHUNK_BOUNDARY_SEARCH_SAMPLES);
        let split_point = find_lowest_energy_boundary(samples_16khz, search_start, max_end);
        ranges.push(chunk_start..split_point);
        chunk_start = split_point;
    }
    ranges
}

fn find_lowest_energy_boundary(
    samples_16khz: &[f32],
    search_start: usize,
    search_end: usize,
) -> usize {
    let mut best_split = search_end;
    let mut lowest_energy = f64::INFINITY;
    let mut frame_start = search_start;
    while frame_start + CHUNK_BOUNDARY_FRAME_SAMPLES <= search_end {
        let frame_end = frame_start + CHUNK_BOUNDARY_FRAME_SAMPLES;
        let frame_energy: f64 = samples_16khz[frame_start..frame_end]
            .iter()
            .map(|&sample| f64::from(sample) * f64::from(sample))
            .sum();
        if frame_energy < lowest_energy {
            lowest_energy = frame_energy;
            best_split = frame_start + CHUNK_BOUNDARY_FRAME_SAMPLES / 2;
        }
        frame_start = frame_end;
    }
    best_split
}

fn is_silent_audio_chunk(audio_chunk: &[f32]) -> bool {
    if audio_chunk.is_empty() {
        return true;
    }
    let energy_sum: f64 = audio_chunk
        .iter()
        .map(|&sample| f64::from(sample) * f64::from(sample))
        .sum();
    let rms = (energy_sum / (audio_chunk.len() as f64)).sqrt();
    rms < f64::from(SILENT_CHUNK_RMS_THRESHOLD)
}

fn open_portable_safetensors(
    runtime: &MlxRuntime,
    weights_path: &Path,
) -> Result<runtime_integration::MlxSafetensors, TranscriptionFailure> {
    let weights_file = File::open(weights_path).map_err(|open_error| {
        // Omit the local filesystem path so load failures stay portable.
        TranscriptionFailure::fatal_execution(format!(
            "could not open {WHISPER_WEIGHTS_FILE_NAME}: {open_error}"
        ))
    })?;
    runtime
        .load_safetensors(weights_file, None)
        .map_err(|load_error| {
            TranscriptionFailure::fatal_execution(format!(
                "could not load {WHISPER_WEIGHTS_FILE_NAME}: {load_error}"
            ))
        })
}

fn map_model_error(error: SpeechModelError) -> TranscriptionFailure {
    match error {
        SpeechModelError::Input(message) => TranscriptionFailure::invalid_request(message),
        SpeechModelError::Artifact(message) => TranscriptionFailure::fatal_execution(message),
        SpeechModelError::Runtime(runtime_error) => {
            TranscriptionFailure::fatal_execution(runtime_error.to_string())
        }
    }
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;
