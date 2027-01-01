//! Validation for native dense Qwen 3.5 artifacts (`qwen3_5`).
//!
//! Zero `layer_additions`, zero MoE router/expert checks, zero 4-lane
//! hyper-connection checks, and zero Apple Neural Engine sidecar checks.

use std::collections::HashMap;
use std::path::Path;

use artifact_validation::{
    ArtifactValidationError, TensorProfile, ValidatedRequiredFile,
    derive_revision_from_config_bytes, ensure_model_directory_exists,
};
use qwen_format::artifacts::{
    MAXIMUM_INDEX_BYTES, Qwen3_5ArtifactError, Qwen3_5ShardIndex, ValidatedQwenArtifactCore,
    captured_required_bytes, collect_qwen_recognized_profiles, read_validated_required_file_bytes,
};
use qwen_format::configuration::{
    Qwen3_5Config, Qwen3_5ConfigError, Qwen3_5FeedForwardArchitecture,
};
use qwen_format::vision::Qwen3_5VisionConfig;
use thiserror::Error;

const DENSE_MODEL_TYPE: &str = "qwen3_5";
const MAXIMUM_CONFIG_BYTES: u64 = 4 * 1024 * 1024;

/// Validated ownership of a native dense Qwen 3.5 artifact (`qwen3_5`).
#[derive(Debug)]
pub struct ValidatedQwen35DenseArtifact {
    core: ValidatedQwenArtifactCore,
}

qwen_format::impl_deref_qwen_artifact_core!(ValidatedQwen35DenseArtifact);

impl ValidatedQwen35DenseArtifact {
    #[must_use]
    pub const fn as_format_artifact(&self) -> &ValidatedQwenArtifactCore {
        &self.core
    }

    #[must_use]
    pub fn text_weight_payload_bytes(&self) -> Option<u64> {
        self.core.resident_text_weight_payload_bytes()
    }
}

qwen_format::define_qwen_artifact_validator!(
    Qwen35DenseArtifactValidator,
    ValidatedQwen35DenseArtifact,
    Qwen35DenseArtifactValidationError,
    validate_dense_artifact,
    "Validates a native dense Qwen 3.5 directory before any GPU allocation."
);

/// Returns whether `model_directory`'s `config.json` declares dense `qwen3_5`.
#[must_use]
pub fn declares_dense_qwen35(model_directory: &Path) -> bool {
    qwen_format::artifacts::directory_declares_model_type(
        model_directory,
        DENSE_MODEL_TYPE,
        MAXIMUM_CONFIG_BYTES,
    )
}

fn validate_dense_artifact(
    model_directory: &Path,
    max_output_tokens: u32,
) -> Result<ValidatedQwen35DenseArtifact, Qwen35DenseArtifactValidationError> {
    ensure_model_directory_exists(model_directory)?;
    let required_files = collect_required_files(model_directory)?;
    let config_bytes = captured_bytes(&required_files, "config.json")?;
    let revision = derive_revision_from_config_bytes(config_bytes);
    let mut config = Qwen3_5Config::from_json_bytes(config_bytes)?;
    if config.feed_forward_architecture() != Qwen3_5FeedForwardArchitecture::Dense
        || config.qwen4_exp_architecture().is_some()
    {
        return Err(Qwen35DenseArtifactValidationError::NotDenseArchitecture);
    }
    let vision_config = Qwen3_5VisionConfig::from_optional_json_bytes(config_bytes)?;
    let (language_profiles, shard_index) = read_shard_index(&required_files, &mut config)?;
    let has_validated_vision_tower =
        qwen_format::artifacts::has_validated_vision_tower(&shard_index, vision_config.as_ref());
    let recognized_profiles = collect_qwen_recognized_profiles(
        &language_profiles,
        vision_config.as_ref(),
        &config,
        has_validated_vision_tower,
    )?;
    let core = ValidatedQwenArtifactCore::build_from_validated_shards(
        model_directory,
        config,
        vision_config,
        required_files,
        shard_index,
        &recognized_profiles,
        has_validated_vision_tower,
        revision,
        max_output_tokens,
    )?;
    Ok(ValidatedQwen35DenseArtifact { core })
}

fn collect_required_files(
    model_directory: &Path,
) -> Result<HashMap<String, ValidatedRequiredFile>, Qwen35DenseArtifactValidationError> {
    Ok(qwen_format::artifacts::validate_sharded_qwen_required_files(model_directory, &[])?)
}

fn read_shard_index(
    required_files: &HashMap<String, ValidatedRequiredFile>,
    config: &mut Qwen3_5Config,
) -> Result<(Vec<TensorProfile>, Qwen3_5ShardIndex), Qwen35DenseArtifactValidationError> {
    let index_file = required_files
        .get("model.safetensors.index.json")
        .ok_or_else(|| ArtifactValidationError::ProfileMissingRequiredFile {
            file_name: "model.safetensors.index.json".to_owned(),
        })?;
    let index_bytes = read_validated_required_file_bytes(index_file, MAXIMUM_INDEX_BYTES)?;
    Ok(qwen_format::artifacts::parse_qwen_shard_index(
        &index_bytes,
        config,
    )?)
}

fn captured_bytes<'files>(
    required_files: &'files HashMap<String, ValidatedRequiredFile>,
    file_name: &str,
) -> Result<&'files [u8], ArtifactValidationError> {
    captured_required_bytes(required_files, file_name)
}

/// Errors returned while validating a native dense Qwen 3.5 artifact.
#[derive(Debug, Error)]
pub enum Qwen35DenseArtifactValidationError {
    #[error("Qwen3.5 dense file or safetensors validation failed: {0}")]
    Artifact(#[from] ArtifactValidationError),
    #[error("Qwen3.5 dense config validation failed: {0}")]
    Config(#[from] Qwen3_5ConfigError),
    #[error("Qwen3.5 dense shard-index validation failed: {0}")]
    ShardIndex(#[from] Qwen3_5ArtifactError),
    #[error("artifact is not a native dense qwen3_5 checkpoint")]
    NotDenseArchitecture,
}

impl Qwen35DenseArtifactValidationError {
    #[must_use]
    pub fn public_failure_reason(&self) -> String {
        match self {
            Self::Artifact(error) => error.public_failure_reason(),
            Self::Config(error) => format!("Qwen3.5 dense config validation failed: {error}"),
            Self::ShardIndex(error) => {
                format!("Qwen3.5 dense shard-index validation failed: {error}")
            }
            Self::NotDenseArchitecture => {
                "artifact is not a native dense qwen3_5 checkpoint".to_owned()
            }
        }
    }
}

#[cfg(test)]
#[path = "dense_artifact_tests.rs"]
mod dense_artifact_tests;
