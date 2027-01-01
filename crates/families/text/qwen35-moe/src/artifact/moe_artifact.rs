//! Validation for native 1-lane sparse MoE Qwen 3.5 artifacts (`qwen3_5_moe`
//! and `qwen3_5_moe_vision`), delegating Expert Atlas bundles to
//! `atlas_artifact`.
//!
//! Zero 4-lane hyper-connection checks, zero N-gram table checks, zero QSA
//! indexer checks, and zero Apple Neural Engine prefill sidecar checks.

use std::path::Path;

use expert_atlas::AtlasManifest;
use qwen_format::artifacts::sharded_validation::{
    register_optional_optiq_metadata, validate_optional_optiq_metadata,
    validate_sharded_qwen_artifact_core,
};
use qwen_format::artifacts::{
    OptiQMetadataError, ValidatedQwenArtifactCore, directory_declares_model_type,
};
use qwen_format::configuration::{Qwen3_5Config, Qwen3_5FeedForwardArchitecture};

use super::atlas_artifact::validate_moe_atlas_artifact;

const MOE_MODEL_TYPES: [&str; 2] = ["qwen3_5_moe", "qwen3_5_moe_vision"];
const MAXIMUM_CONFIG_BYTES: u64 = 4 * 1024 * 1024;

/// Validated ownership of a native 1-lane sparse MoE Qwen 3.5 artifact.
#[derive(Debug)]
pub struct ValidatedQwen35MoeArtifact {
    pub(crate) core: ValidatedQwenArtifactCore,
    pub(crate) expert_atlas: Option<AtlasManifest>,
}

qwen_format::impl_deref_qwen_artifact_core!(ValidatedQwen35MoeArtifact);

impl ValidatedQwen35MoeArtifact {
    #[must_use]
    pub const fn as_format_artifact(&self) -> &ValidatedQwenArtifactCore {
        &self.core
    }

    #[must_use]
    pub const fn expert_atlas(&self) -> Option<&AtlasManifest> {
        self.expert_atlas.as_ref()
    }

    #[must_use]
    pub fn text_weight_payload_bytes(&self) -> Option<u64> {
        Some(self.core.total_payload_bytes)
    }
}

qwen_format::define_qwen_artifact_validator!(
    Qwen35MoeArtifactValidator,
    ValidatedQwen35MoeArtifact,
    Qwen35MoeArtifactValidationError,
    validate_moe_artifact,
    "Validates a native 1-lane sparse MoE Qwen 3.5 directory before any GPU allocation."
);

/// Returns whether `model_directory`'s `config.json` declares `qwen3_5_moe`
/// or `qwen3_5_moe_vision`.
#[must_use]
pub fn declares_qwen35_moe(model_directory: &Path) -> bool {
    MOE_MODEL_TYPES.iter().any(|model_type| {
        directory_declares_model_type(model_directory, model_type, MAXIMUM_CONFIG_BYTES)
    })
}

fn validate_moe_artifact(
    model_directory: &Path,
    max_output_tokens: u32,
) -> Result<ValidatedQwen35MoeArtifact, Qwen35MoeArtifactValidationError> {
    if expert_atlas::declares_atlas_manifest(model_directory) {
        artifact_validation::ensure_model_directory_exists(model_directory)?;
        return validate_moe_atlas_artifact(model_directory, max_output_tokens);
    }
    let mut extra_profiles = Vec::new();
    register_optional_optiq_metadata(&mut extra_profiles, model_directory);
    let core = validate_sharded_qwen_artifact_core(
        model_directory,
        max_output_tokens,
        &extra_profiles,
        |config_bytes, required_files| {
            let config = parse_and_verify_moe_config(config_bytes)?;
            validate_optional_optiq_metadata::<Qwen35MoeArtifactValidationError>(
                required_files,
                &config,
                MAXIMUM_OPTIQ_METADATA_BYTES,
            )?;
            Ok::<_, Qwen35MoeArtifactValidationError>(config)
        },
    )?;
    Ok(ValidatedQwen35MoeArtifact {
        core,
        expert_atlas: None,
    })
}

pub(super) fn parse_and_verify_moe_config(
    config_bytes: &[u8],
) -> Result<Qwen3_5Config, Qwen35MoeArtifactValidationError> {
    let config = Qwen3_5Config::from_json_bytes(config_bytes)?;
    if config.feed_forward_architecture() != Qwen3_5FeedForwardArchitecture::MixtureOfExperts
        || config.qwen4_exp_architecture().is_some()
    {
        return Err(Qwen35MoeArtifactValidationError::NotMoeArchitecture);
    }
    Ok(config)
}

pub(super) const MAXIMUM_OPTIQ_METADATA_BYTES: usize = 16 * 1024 * 1024;

qwen_format::define_qwen_artifact_validation_error!(
    /// Errors returned while validating a native 1-lane sparse MoE Qwen 3.5 artifact.
    pub enum Qwen35MoeArtifactValidationError {
        "Qwen3.5 MoE",
        mismatch => NotMoeArchitecture : "artifact is not a native 1-lane sparse MoE qwen3_5_moe checkpoint",
        OptiQMetadata(OptiQMetadataError) => "OptiQ metadata validation failed"
    }
);

#[cfg(test)]
#[path = "moe_artifact_tests.rs"]
mod moe_artifact_tests;
