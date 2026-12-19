//! Recognition and artifact verification for HuggingFace Whisper checkpoints.

use std::path::Path;

use model_discovery::bounded_artifact_file::read_json;
use model_discovery::{ModelFamily, TranscriptionModelCapabilities};
use serde_json::Value;

/// Family identifier shared across discovery, catalog, IPC, and worker startup.
pub const WHISPER_MODEL_FAMILY: ModelFamily = ModelFamily::named("whisper");
pub const WHISPER_CONFIGURATION_FILE_NAME: &str = "config.json";
pub const WHISPER_GENERATION_CONFIG_FILE_NAME: &str = "generation_config.json";
pub const WHISPER_WEIGHTS_FILE_NAME: &str = "model.safetensors";
pub const WHISPER_TOKENIZER_FILE_NAME: &str = "tokenizer.json";

/// Maximum `config.json` / `generation_config.json` size accepted during discovery.
const MAXIMUM_CONFIGURATION_BYTES: u64 = 1024 * 1024;

/// Matches HuggingFace Whisper checkpoints (`"model_type": "whisper"`).
#[must_use]
pub fn is_whisper_model_type(model_type: Option<&str>) -> bool {
    matches!(model_type, Some("whisper"))
}

/// Verifies the Whisper folder contains `config.json`, `model.safetensors`,
/// and `tokenizer.json`, and derives multilingual capability metadata.
#[must_use]
pub fn whisper_transcription_capabilities(
    model_directory: &Path,
) -> Option<TranscriptionModelCapabilities> {
    let config_document: Value = read_json(
        &model_directory.join(WHISPER_CONFIGURATION_FILE_NAME),
        MAXIMUM_CONFIGURATION_BYTES,
    )
    .ok()?;
    if !is_whisper_configuration(&config_document) {
        return None;
    }
    if !is_non_empty_file(&model_directory.join(WHISPER_WEIGHTS_FILE_NAME))
        || !is_non_empty_file(&model_directory.join(WHISPER_TOKENIZER_FILE_NAME))
    {
        return None;
    }
    let is_multilingual = detect_multilingual(&config_document, model_directory);
    Some(TranscriptionModelCapabilities {
        model_family: WHISPER_MODEL_FAMILY,
        is_multilingual,
    })
}

fn is_whisper_configuration(config_document: &Value) -> bool {
    let has_whisper_type =
        config_document.get("model_type").and_then(Value::as_str) == Some("whisper");
    let has_required_dimensions = positive_u64(config_document, "d_model")
        && positive_u64(config_document, "encoder_layers")
        && positive_u64(config_document, "decoder_layers")
        && positive_u64(config_document, "num_mel_bins")
        && positive_u64(config_document, "vocab_size");
    has_whisper_type && has_required_dimensions
}

fn detect_multilingual(config_document: &Value, model_directory: &Path) -> bool {
    if let Ok(generation_document) = read_json::<Value>(
        &model_directory.join(WHISPER_GENERATION_CONFIG_FILE_NAME),
        MAXIMUM_CONFIGURATION_BYTES,
    ) && let Some(flag) = generation_document
        .get("is_multilingual")
        .and_then(Value::as_bool)
    {
        return flag;
    }
    // English-only OpenAI Whisper models have vocab_size 51864; multilingual
    // v1/v2 have 51865 and v3/turbo have 51866.
    config_document
        .get("vocab_size")
        .and_then(Value::as_u64)
        .is_some_and(|vocab_size| vocab_size >= 51_865)
}

fn positive_u64(document: &Value, field_name: &str) -> bool {
    document
        .get(field_name)
        .and_then(Value::as_u64)
        .is_some_and(|count| count > 0)
}

fn is_non_empty_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
}

#[cfg(test)]
#[path = "whisper_tests.rs"]
mod tests;
