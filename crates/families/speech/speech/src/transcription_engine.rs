//! The worker-facing seam of a speech-recognition (transcription) model family.
//!
//! Transcription runs one audio window per worker-loop step so long recordings
//! can answer `Cancel`, memory-limit updates, and busy refusals between chunks.
//! Workers without a transcription model use [`TranscriptionUnavailableEngine`];
//! the inference worker uses `Box<dyn TranscriptionEngine>`.

use std::path::PathBuf;

use memory_policy::live_memory_limit::LiveMemoryLimitEngine;
use transcription_contract::{TranscriptionFailure, TranscriptionRequest};

use crate::speech_engine::SpeechMemoryEngine;

/// What a loaded transcription engine offers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TranscriptionEngineLoadResult {
    pub model_id: String,
    pub is_multilingual: bool,
}

/// The completed output of one transcription request.
#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptionEngineOutput {
    pub text: String,
    pub detected_language: Option<String>,
    pub duration_seconds: f64,
    pub elapsed_millis: u64,
}

/// Result of advancing an active transcription request by one chunk.
#[derive(Clone, Debug, PartialEq)]
pub enum TranscriptionEngineStep {
    /// At least one chunk remains to be decoded on the next worker loop turn.
    InProgress,
    /// All audio chunks have been decoded and the engine has cleaned up MLX memory.
    Completed(TranscriptionEngineOutput),
}

/// Factory contract implemented by each speech-recognition model family so the
/// inference worker constructs engines generically by family type.
pub trait TranscriptionFamily {
    fn build_engine(
        model_id: String,
        model_directory: PathBuf,
        effective_mlx_memory_ceiling_bytes: usize,
        mlx_buffer_cache_limit_bytes: usize,
    ) -> Box<dyn TranscriptionEngine>;
}

pub trait TranscriptionEngine: SpeechMemoryEngine {
    /// Loads the speech recognition model; called once before any request.
    fn load(&mut self) -> Result<TranscriptionEngineLoadResult, TranscriptionFailure>;

    /// Prepares one validated audio request for chunk-by-chunk transcription.
    fn start_transcription(
        &mut self,
        transcription_request: &TranscriptionRequest,
    ) -> Result<(), TranscriptionFailure>;

    /// Decodes the next audio chunk, returning `Completed` once the final chunk finishes.
    fn advance_transcription(&mut self) -> Result<TranscriptionEngineStep, TranscriptionFailure>;

    /// Cancels an active transcription request and releases transient MLX buffers.
    fn cancel_transcription(&mut self);

    /// Convenience helper that runs `start_transcription` through completion in one call.
    fn transcribe(
        &mut self,
        transcription_request: &TranscriptionRequest,
    ) -> Result<TranscriptionEngineOutput, TranscriptionFailure> {
        self.start_transcription(transcription_request)?;
        loop {
            match self.advance_transcription()? {
                TranscriptionEngineStep::InProgress => {}
                TranscriptionEngineStep::Completed(output) => return Ok(output),
            }
        }
    }
}

/// The transcription slot of a worker whose model does not transcribe speech.
#[doc(hidden)]
pub struct TranscriptionUnavailableEngine;

impl LiveMemoryLimitEngine for TranscriptionUnavailableEngine {}
impl SpeechMemoryEngine for TranscriptionUnavailableEngine {}

impl TranscriptionEngine for TranscriptionUnavailableEngine {
    fn load(&mut self) -> Result<TranscriptionEngineLoadResult, TranscriptionFailure> {
        Err(TranscriptionFailure::fatal_execution(
            "the selected model does not transcribe speech",
        ))
    }

    fn start_transcription(
        &mut self,
        _transcription_request: &TranscriptionRequest,
    ) -> Result<(), TranscriptionFailure> {
        Err(TranscriptionFailure::fatal_execution(
            "the selected model does not transcribe speech",
        ))
    }

    fn advance_transcription(&mut self) -> Result<TranscriptionEngineStep, TranscriptionFailure> {
        Err(TranscriptionFailure::fatal_execution(
            "the selected model does not transcribe speech",
        ))
    }

    fn cancel_transcription(&mut self) {}
}

/// A boxed engine is an engine, so the inference worker can hold whichever
/// transcription family its factory built without naming each family in its type.
impl TranscriptionEngine for Box<dyn TranscriptionEngine> {
    fn load(&mut self) -> Result<TranscriptionEngineLoadResult, TranscriptionFailure> {
        self.as_mut().load()
    }

    fn start_transcription(
        &mut self,
        transcription_request: &TranscriptionRequest,
    ) -> Result<(), TranscriptionFailure> {
        self.as_mut().start_transcription(transcription_request)
    }

    fn advance_transcription(&mut self) -> Result<TranscriptionEngineStep, TranscriptionFailure> {
        self.as_mut().advance_transcription()
    }

    fn cancel_transcription(&mut self) {
        self.as_mut().cancel_transcription();
    }

    fn transcribe(
        &mut self,
        transcription_request: &TranscriptionRequest,
    ) -> Result<TranscriptionEngineOutput, TranscriptionFailure> {
        self.as_mut().transcribe(transcription_request)
    }
}
