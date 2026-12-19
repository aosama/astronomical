//! Typed speech-to-text (transcription) requests and worker-boundary checks.

use serde::{Deserialize, Serialize};
use transcription_contract::{TranscriptionFailure, TranscriptionRequest};

use crate::RequestId;

/// One speech-to-text request sent to the local inference worker.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TranscriptionCommand {
    pub request_id: RequestId,
    pub model: String,
    /// Uploaded audio file bytes (RIFF WAV) carried as base64 over the JSON IPC wire.
    #[serde(with = "crate::base64_bytes")]
    pub audio_bytes: Vec<u8>,
    /// Optional ISO-639 language hint (e.g. `"en"`).
    pub language: Option<String>,
    /// Optional prompt hint for terminology.
    pub prompt: Option<String>,
}

impl TranscriptionCommand {
    /// Independently re-validates the request after it crosses the worker trust boundary.
    pub fn validated_request(&self) -> Result<TranscriptionRequest, TranscriptionFailure> {
        if self.model.trim().is_empty() {
            return Err(TranscriptionFailure::invalid_request(
                "model id must not be empty",
            ));
        }
        TranscriptionRequest::new(
            self.audio_bytes.clone(),
            self.language.clone(),
            self.prompt.clone(),
        )
        .map_err(|validation_error| {
            TranscriptionFailure::invalid_request(validation_error.to_string())
        })
    }
}

/// What a loaded speech recognition model advertises to the daemon.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerTranscriptionCapabilities {
    pub is_multilingual: bool,
}

#[cfg(test)]
#[path = "transcription_tests.rs"]
mod tests;
