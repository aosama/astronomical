//! How discovery recognizes the Whisper speech-recognition family: its
//! `model_type` recognizer, folder checks, and capability metadata. Never
//! links MLX so the daemon can discover folders without loading engines.

mod discovery;
mod family_description;

pub use discovery::{
    WHISPER_CONFIGURATION_FILE_NAME, WHISPER_GENERATION_CONFIG_FILE_NAME, WHISPER_MODEL_FAMILY,
    WHISPER_TOKENIZER_FILE_NAME, WHISPER_WEIGHTS_FILE_NAME, is_whisper_model_type,
    whisper_transcription_capabilities,
};
pub use family_description::{WHISPER_FAMILY_DESCRIPTION, discover_whisper_model};
