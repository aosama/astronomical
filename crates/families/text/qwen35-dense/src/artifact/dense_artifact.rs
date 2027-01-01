//! Validation for native dense Qwen 3.5 artifacts (`qwen3_5`).
//!
//! Zero `layer_additions`, zero MoE router/expert checks, zero 4-lane
//! hyper-connection checks, and zero Apple Neural Engine sidecar checks.

use std::path::Path;

use qwen_format::artifacts::ValidatedQwenArtifactCore;
use qwen_format::artifacts::sharded_validation::validate_sharded_qwen_artifact_core;
use qwen_format::configuration::{Qwen3_5Config, Qwen3_5FeedForwardArchitecture};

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
    let core = validate_sharded_qwen_artifact_core(
        model_directory,
        max_output_tokens,
        &[],
        |config_bytes, _required_files| {
            let config = Qwen3_5Config::from_json_bytes(config_bytes)?;
            if config.feed_forward_architecture() != Qwen3_5FeedForwardArchitecture::Dense
                || config.qwen4_exp_architecture().is_some()
            {
                return Err(Qwen35DenseArtifactValidationError::NotDenseArchitecture);
            }
            Ok(config)
        },
    )?;
    Ok(ValidatedQwen35DenseArtifact { core })
}

qwen_format::define_qwen_artifact_validation_error!(
    /// Errors returned while validating a native dense Qwen 3.5 artifact.
    pub enum Qwen35DenseArtifactValidationError {
        "Qwen3.5 dense",
        mismatch => NotDenseArchitecture : "artifact is not a native dense qwen3_5 checkpoint"
    }
);

#[cfg(test)]
#[path = "dense_artifact_tests.rs"]
mod dense_artifact_tests;
