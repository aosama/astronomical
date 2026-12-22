//! How discovery recognizes the Whisper speech-recognition family and reads
//! one of its folders into the neutral discovery contract.

use std::path::Path;

use crate::{DiscoveredModel, ModelFamilyDescription, ModelKind, discover_transcription_model};

use crate::families::whisper::{
    WHISPER_MODEL_FAMILY, WHISPER_WEIGHTS_FILE_NAME, is_whisper_model_type,
    whisper_transcription_capabilities,
};

/// How discovery recognizes and reads a folder of this family.
pub const WHISPER_FAMILY_DESCRIPTION: ModelFamilyDescription =
    ModelFamilyDescription::recognized_by_model_type(
        WHISPER_MODEL_FAMILY,
        ModelKind::Transcription,
        is_whisper_model_type,
        discover_whisper_model,
    );

/// Projects a Whisper folder into the neutral discovery contract.
pub fn discover_whisper_model(model_directory: &Path, model_id: &str) -> Option<DiscoveredModel> {
    discover_transcription_model(
        model_directory,
        model_id,
        whisper_transcription_capabilities(model_directory)?,
        WHISPER_WEIGHTS_FILE_NAME,
    )
}
