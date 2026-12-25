//! Checkpoint family registry mapping a local model directory's `config.json`
//! to its [`ModelDatabaseBackend`] implementation (`#3451`).
//!
//! Centralizing family dispatch here keeps the CLI, DDL renderer, `EXPLAIN`
//! formatter, and DML commands completely decoupled from `qwen4` (and ready for
//! additional sparse MoE architectures such as `Ergo`).

use std::fs;
use std::path::Path;

use model_sql_contract::{ModelDatabaseBackend, ModelSqlError};

use crate::qwen4::Qwen4DatabaseBackend;

/// Resolves the [`ModelDatabaseBackend`] that owns `model_directory` by
/// inspecting `config.json` on disk without loading weights or touching the GPU.
pub fn resolve_backend_for_model(
    model_directory: &Path,
) -> Result<Box<dyn ModelDatabaseBackend>, ModelSqlError> {
    if !model_directory.is_dir() {
        return Err(ModelSqlError::MissingModelDirectory {
            path: model_directory.display().to_string(),
        });
    }
    let config_path = model_directory.join("config.json");
    let raw_config =
        fs::read_to_string(&config_path).map_err(|io_error| ModelSqlError::ArtifactValidation {
            detail: format!("failed to read {}: {io_error}", config_path.display()),
        })?;
    let parsed: serde_json::Value = serde_json::from_str(&raw_config).map_err(|parse_error| {
        ModelSqlError::ArtifactValidation {
            detail: format!("invalid {}: {parse_error}", config_path.display()),
        }
    })?;
    let detected_type = extract_model_type(&parsed).unwrap_or("unknown");
    if is_qwen4_family_config(&parsed, detected_type) {
        return Ok(Box::new(Qwen4DatabaseBackend));
    }
    Err(ModelSqlError::UnsupportedArchitecture {
        detail: format!(
            "model_type `{detected_type}` in {} has no registered model-sql backend yet (supported: qwen4)",
            config_path.display()
        ),
    })
}

fn extract_model_type(config: &serde_json::Value) -> Option<&str> {
    config
        .get("text_config")
        .and_then(|text| text.get("model_type"))
        .and_then(serde_json::Value::as_str)
        .or_else(|| config.get("model_type").and_then(serde_json::Value::as_str))
}

fn is_qwen4_family_config(config: &serde_json::Value, model_type: &str) -> bool {
    let lowered = model_type.to_ascii_lowercase();
    if lowered.contains("qwen4") || lowered.contains("qwen3_5") {
        return true;
    }
    config
        .get("architectures")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|architectures| {
            architectures.iter().any(|entry| {
                entry.as_str().is_some_and(|name| {
                    let lower_arch = name.to_ascii_lowercase();
                    lower_arch.contains("qwen4") || lower_arch.contains("qwen3_5")
                })
            })
        })
}
