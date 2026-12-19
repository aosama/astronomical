//! The worker-facing seam of a speech-recognition (transcription) model family.
//!
//! Like decisions and embeddings, a transcription request runs in one call and
//! returns the transcribed text together with detected language and audio
//! duration. Workers without a transcription model use
//! [`TranscriptionUnavailableEngine`]; the inference worker uses
//! `Box<dyn TranscriptionEngine>`.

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

pub trait TranscriptionEngine: SpeechMemoryEngine {
    /// Loads the speech recognition model; called once before any request.
    fn load(&mut self) -> Result<TranscriptionEngineLoadResult, TranscriptionFailure>;

    /// Transcribes one validated audio request into text.
    fn transcribe(
        &mut self,
        transcription_request: &TranscriptionRequest,
    ) -> Result<TranscriptionEngineOutput, TranscriptionFailure>;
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

    fn transcribe(
        &mut self,
        _transcription_request: &TranscriptionRequest,
    ) -> Result<TranscriptionEngineOutput, TranscriptionFailure> {
        Err(TranscriptionFailure::fatal_execution(
            "the selected model does not transcribe speech",
        ))
    }
}

/// A boxed engine is an engine, so the inference worker can hold whichever
/// transcription family its factory built without naming each family in its type.
impl TranscriptionEngine for Box<dyn TranscriptionEngine> {
    fn load(&mut self) -> Result<TranscriptionEngineLoadResult, TranscriptionFailure> {
        self.as_mut().load()
    }

    fn transcribe(
        &mut self,
        transcription_request: &TranscriptionRequest,
    ) -> Result<TranscriptionEngineOutput, TranscriptionFailure> {
        self.as_mut().transcribe(transcription_request)
    }
}
