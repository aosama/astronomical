//! Failure reasons shared across transcription engines, the worker wire, and
//! the daemon REST surface.

use serde::{Deserialize, Serialize};
use speech_contract::bounded_failure_reason;
use thiserror::Error;

/// Why a transcription request could not be completed.
#[derive(Clone, Debug, Deserialize, Eq, Error, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptionFailure {
    /// The caller sent audio or parameters that cannot be transcribed.
    #[error("invalid transcription request: {reason}")]
    InvalidRequest { reason: String },
    /// Another request is already occupying the worker.
    #[error("the transcription engine is busy with another request")]
    EngineBusy,
    /// The request was cancelled before it finished.
    #[error("the transcription request was cancelled")]
    Cancelled,
    /// The model failed to run on valid input.
    #[error("transcription failed: {reason}")]
    FatalExecution { reason: String },
}

impl TranscriptionFailure {
    /// A caller-fixable failure, its reason cut to the shared 512-character bound.
    #[must_use]
    pub fn invalid_request(reason: impl Into<String>) -> Self {
        let bounded = bounded_failure_reason(reason.into());
        Self::InvalidRequest { reason: bounded }
    }

    /// A server-side failure, its reason cut to the shared 512-character bound.
    #[must_use]
    pub fn fatal_execution(reason: impl Into<String>) -> Self {
        let bounded = bounded_failure_reason(reason.into());
        Self::FatalExecution { reason: bounded }
    }
}

#[cfg(test)]
#[path = "transcription_failure_tests.rs"]
mod tests;
