//! Whisper as an Astronomical `TranscriptionEngine`: decodes WAV input,
//! resamples to 16 kHz mono, runs 30-second log-Mel + encoder + decoder windows
//! (with `astro_decoder_state_cache`) on MLX, and decodes the resulting tokens
//! to text.

use std::path::PathBuf;
use std::time::Instant;

use memory_policy::live_memory_limit::{LiveMemoryLimitEngine, LiveMemoryLimitRefusal};
use memory_policy::telemetry::{MlxMemoryLimitAdjustment, MlxMemoryTelemetry};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use speech::speech_engine::SpeechMemoryEngine;
use speech::speech_models::checkpoint_tensors::{
    CheckpointTensors, load_safetensors_file, weights_file_bytes,
};
use speech::speech_models::speech_memory::{
    SpeechMemoryAccount, update_speech_engine_memory_limit,
};
use speech::speech_models::speech_model_error::SpeechModelError;
use speech::transcription_engine::{
    TranscriptionEngine, TranscriptionEngineLoadResult, TranscriptionEngineOutput,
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

/// Marker type used by the worker family table to construct Whisper engines.
pub struct WhisperTranscriptionFamily;

struct LoadedWhisper {
    runtime: MlxRuntime,
    config: WhisperConfiguration,
    mel_frontend: WhisperMelFrontend,
    encoder: WhisperAudioEncoder,
    decoder: WhisperTextDecoder,
    tokenizer: Tokenizer,
    memory_account: SpeechMemoryAccount,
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
        let runtime = MlxRuntime::initialize(memory_limits)
            .map_err(|error| TranscriptionFailure::fatal_execution(error.to_string()))?;
        let config = WhisperConfiguration::load_from_directory(&self.model_directory)
            .map_err(map_model_error)?;
        let weights_path = self.model_directory.join(WHISPER_WEIGHTS_FILE_NAME);
        let safetensors =
            load_safetensors_file(&runtime, &weights_path).map_err(map_model_error)?;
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
        let resident_bytes = weights_file_bytes(&weights_path);
        let memory_account = SpeechMemoryAccount::new(
            self.effective_mlx_memory_ceiling_bytes as u64,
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
            memory_account,
        });
        Ok(TranscriptionEngineLoadResult {
            model_id: self.model_id.clone(),
            is_multilingual,
        })
    }

    fn transcribe(
        &mut self,
        transcription_request: &TranscriptionRequest,
    ) -> Result<TranscriptionEngineOutput, TranscriptionFailure> {
        let started_at = Instant::now();
        let decoded_audio = decode_wav_to_mono_f32(&transcription_request.audio_bytes)
            .map_err(|error| TranscriptionFailure::invalid_request(error.to_string()))?;
        let resampled_audio =
            resample_mono_to_16khz(&decoded_audio.samples, decoded_audio.sample_rate_hertz);
        let loaded = self.loaded.as_mut().ok_or_else(|| {
            TranscriptionFailure::fatal_execution("Whisper model has not been loaded yet")
        })?;

        // `transcription_request.prompt` is accepted and validated at the API
        // contract layer for OpenAI parity; initial greedy decoding relies on
        // the audio and optional language hint directly.
        let transcription_outcome = transcribe_chunks(
            loaded,
            &resampled_audio,
            transcription_request.language.as_deref(),
        );
        loaded
            .memory_account
            .clean_up_after_request(&loaded.runtime);
        let (text, detected_language) = transcription_outcome?;
        Ok(TranscriptionEngineOutput {
            text,
            detected_language,
            duration_seconds: decoded_audio.duration_seconds,
            elapsed_millis: started_at.elapsed().as_millis() as u64,
        })
    }
}

impl SpeechMemoryEngine for WhisperTranscriptionEngine {
    fn minimum_mlx_memory_ceiling_bytes(&self) -> u64 {
        let weights_bytes =
            weights_file_bytes(&self.model_directory.join(WHISPER_WEIGHTS_FILE_NAME));
        weights_bytes.saturating_add(128 * 1024 * 1024).max(1)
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

/// RMS threshold (~-80 dBFS) below which a 30-second window is pure digital
/// silence. Whisper's `begin_suppress_tokens` forbids emitting `<|endoftext|>`
/// on step 0, which otherwise forces hallucinations ("Thank you.", "you") on
/// muted or empty recordings.
const SILENT_CHUNK_RMS_THRESHOLD: f32 = 1e-4;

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

fn transcribe_chunks(
    loaded: &LoadedWhisper,
    samples_16khz: &[f32],
    requested_language: Option<&str>,
) -> Result<(String, Option<String>), TranscriptionFailure> {
    let mut chunk_texts = Vec::new();
    let mut resolved_language: Option<String> = requested_language.map(str::to_owned);
    for audio_chunk in samples_16khz.chunks(WHISPER_CHUNK_SAMPLES) {
        if is_silent_audio_chunk(audio_chunk) {
            continue;
        }
        let mel_features = loaded
            .mel_frontend
            .log_mel_spectrogram(&loaded.runtime, audio_chunk)
            .map_err(map_model_error)?;
        let encoder_states = loaded
            .encoder
            .encode(&loaded.runtime, &mel_features)
            .map_err(map_model_error)?;
        let (token_ids, detected_language) = loaded
            .decoder
            .decode_greedy(
                &loaded.runtime,
                &loaded.config,
                &encoder_states,
                resolved_language.as_deref(),
            )
            .map_err(map_model_error)?;
        if resolved_language.is_none() {
            resolved_language = detected_language;
        }
        let decoded_chunk = loaded.tokenizer.decode(&token_ids, true).map_err(|error| {
            TranscriptionFailure::fatal_execution(format!(
                "could not decode Whisper tokens: {error}"
            ))
        })?;
        let trimmed_chunk = decoded_chunk.trim();
        if !trimmed_chunk.is_empty() {
            chunk_texts.push(trimmed_chunk.to_owned());
        }
    }
    Ok((chunk_texts.join(" "), resolved_language))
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
