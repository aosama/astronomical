//! Model resolution and worker-command assembly for `POST /v1/audio/transcriptions`.

use config::{DiscoveredModel, ModelCapabilities};
use ipc_protocol::{RequestId, TranscriptionCommand};
use transcription_contract::TranscriptionRequest;

use crate::serving::helper_model_resolution::{
    HelperModelKind, HelperModelResolutionError, resolve_helper_model,
};

/// Default speech-recognition model chosen when callers omit `model` and
/// multiple transcription models are installed.
pub(crate) const BUILTIN_DEFAULT_TRANSCRIPTION_MODEL_ID: &str = "whisper-base";

const TRANSCRIPTION_MODEL_KIND: HelperModelKind = HelperModelKind {
    is_of_kind: is_transcription_model,
    builtin_default_model_id: BUILTIN_DEFAULT_TRANSCRIPTION_MODEL_ID,
};

fn is_transcription_model(capabilities: &ModelCapabilities) -> bool {
    matches!(capabilities, ModelCapabilities::Transcription(_))
}

/// Why no transcription model could be selected for the request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum TranscriptionModelResolutionError {
    ModelNotFound { requested_model: String },
    NotATranscriptionModel { requested_model: String },
    NoTranscriptionModelInstalled,
    MultipleTranscriptionModelsInstalled { installed_model_ids: Vec<String> },
}

pub(crate) fn resolve_transcription_model(
    discovered_models: &[DiscoveredModel],
    resident_model_id: Option<&str>,
    requested_model: Option<&str>,
) -> Result<String, TranscriptionModelResolutionError> {
    resolve_helper_model(
        discovered_models,
        resident_model_id,
        requested_model,
        &TRANSCRIPTION_MODEL_KIND,
    )
    .map_err(|error| match error {
        HelperModelResolutionError::ModelNotFound => {
            TranscriptionModelResolutionError::ModelNotFound {
                requested_model: requested_model.unwrap_or_default().to_owned(),
            }
        }
        HelperModelResolutionError::ModelOfAnotherKind => {
            TranscriptionModelResolutionError::NotATranscriptionModel {
                requested_model: requested_model.unwrap_or_default().to_owned(),
            }
        }
        HelperModelResolutionError::NoneInstalled => {
            TranscriptionModelResolutionError::NoTranscriptionModelInstalled
        }
        HelperModelResolutionError::SeveralInstalled {
            installed_model_ids,
        } => TranscriptionModelResolutionError::MultipleTranscriptionModelsInstalled {
            installed_model_ids,
        },
    })
}

pub(crate) fn build_transcription_command(
    request_identifier: u64,
    resolved_model_id: &str,
    transcription_request: TranscriptionRequest,
) -> TranscriptionCommand {
    TranscriptionCommand {
        request_id: RequestId::new(request_identifier),
        model: resolved_model_id.to_owned(),
        audio_bytes: transcription_request.audio_bytes,
        language: transcription_request.language,
        prompt: transcription_request.prompt,
    }
}
