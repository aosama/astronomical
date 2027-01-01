use std::collections::HashMap;
use std::path::Path;

use thiserror::Error;

use crate::TensorProfile;
use artifact_validation::{
    ArtifactValidationError, ValidatedRequiredFile, ensure_model_directory_exists,
};
pub(super) use qwen_format::artifacts::derive_revision_from_config_bytes;

use super::artifact_helpers::{captured_required_file_bytes, read_required_file_bytes};
use super::optiq_metadata_validation::{
    register_optional_optiq_metadata, validate_optional_optiq_metadata,
};
use super::validated_artifact::ValidatedQwen3_5Artifact;
use super::vision_tensor_spec;
use super::vision_validation;
use super::{OptiQMetadataError, Qwen3_5Config, Qwen3_5ConfigError, Qwen3_5VisionConfig};
use super::{Qwen3_5ArtifactError, Qwen3_5ShardIndex};

qwen_format::define_qwen_artifact_validator!(
    Qwen3_5ArtifactValidator,
    ValidatedQwen3_5Artifact,
    Qwen3_5ArtifactValidationError,
    validate_qwen3_5_artifact,
    "Validates the complete Qwen3.5 artifact before any native allocation."
);

fn validate_qwen3_5_artifact(
    model_directory: &Path,
    max_output_tokens: u32,
) -> Result<ValidatedQwen3_5Artifact, Qwen3_5ArtifactValidationError> {
    ensure_model_directory_exists(model_directory)?;

    // An Expert Atlas model declares itself with its manifest and carries
    // no shard index; it validates against its own manifest and resident
    // weight bundle. The manifest's format is checked, not just its file
    // name: a stock checkpoint may ship an unrelated `manifest.json`.
    if expert_atlas::declares_atlas_manifest(model_directory) {
        return Qwen3_5ArtifactValidator::validate_atlas_artifact(
            model_directory,
            max_output_tokens,
        );
    }

    let required_files = validated_core_required_files(model_directory)?;
    let ParsedArtifactConfig {
        mut config,
        vision_config,
        revision,
    } = parsed_artifact_config(&required_files)?;

    let (language_tensor_profiles, shard_index) =
        read_and_parse_shard_index(&required_files, &mut config)?;
    let validated_vision_tower_storage =
        vision_validation::validate_vision_tower_inventory_with_directory(
            model_directory,
            &shard_index,
            vision_config.as_ref(),
            &config,
        )?;
    let has_separate_vision_sidecar = validated_vision_tower_storage.has_separate_sidecar();
    let has_validated_vision_tower = validated_vision_tower_storage.has_validated_vision_tower();
    let ane_vision_sidecar = validated_vision_tower_storage.into_ane_vision_sidecar();
    let ane_prefill_sidecar = validate_optional_ane_prefill_sidecar(model_directory, &config)?;
    let recognized_tensor_profiles = collect_recognized_tensor_profiles(
        &language_tensor_profiles,
        vision_config.as_ref(),
        &config,
        ane_vision_sidecar.is_some(),
    )?;
    let mut core = qwen_format::artifacts::ValidatedQwenArtifactCore::build_from_validated_shards(
        model_directory,
        config,
        vision_config,
        required_files,
        shard_index,
        &recognized_tensor_profiles,
        has_validated_vision_tower,
        revision,
        max_output_tokens,
    )?;
    let (total_payload_bytes, revision) = combine_sidecar_payload_and_revision(
        core.total_payload_bytes,
        core.revision,
        ane_vision_sidecar.as_ref(),
        ane_prefill_sidecar.as_ref(),
    )?;
    core.total_payload_bytes = total_payload_bytes;
    core.revision = revision;

    Ok(ValidatedQwen3_5Artifact {
        core,
        has_separate_vision_sidecar,
        ane_vision_sidecar,
        ane_prefill_sidecar,
        expert_atlas: None,
    })
}

fn read_and_parse_shard_index(
    required_files: &HashMap<String, ValidatedRequiredFile>,
    config: &mut Qwen3_5Config,
) -> Result<(Vec<TensorProfile>, Qwen3_5ShardIndex), Qwen3_5ArtifactValidationError> {
    let shard_index_bytes = read_required_file_bytes(
        required_files
            .get("model.safetensors.index.json")
            .ok_or_else(|| ArtifactValidationError::ProfileMissingRequiredFile {
                file_name: "model.safetensors.index.json".to_owned(),
            })?,
    )?;
    Ok(qwen_format::artifacts::parse_qwen_shard_index(
        &shard_index_bytes,
        config,
    )?)
}

fn collect_recognized_tensor_profiles(
    language_tensor_profiles: &[TensorProfile],
    vision_config: Option<&Qwen3_5VisionConfig>,
    config: &Qwen3_5Config,
    has_ane_vision_sidecar: bool,
) -> Result<Vec<TensorProfile>, Qwen3_5ArtifactValidationError> {
    let mut recognized = language_tensor_profiles.to_vec();
    if !has_ane_vision_sidecar && let Some(vision_config) = vision_config {
        recognized.extend(
            vision_tensor_spec::qwen3_5_vision_tensor_profiles_for_model(vision_config, config)?,
        );
    }
    Ok(recognized)
}

fn validate_optional_ane_prefill_sidecar(
    model_directory: &Path,
    config: &Qwen3_5Config,
) -> Result<
    Option<artifact_validation::qwen_ane_manifests::ValidatedQwenAnePrefillSidecar>,
    Qwen3_5ArtifactValidationError,
> {
    let sidecar =
        artifact_validation::qwen_ane_manifests::QwenAnePrefillManifest::read_optional_from_directory(
            model_directory,
        )
        .map_err(
            |error| Qwen3_5ArtifactError::InvalidNeuralEnginePrefillSidecar {
                description: error.to_string(),
            },
        )?;
    let Some(sidecar) = sidecar else {
        return Ok(None);
    };
    let expected_layers = config.layer_count() as usize;
    if sidecar.manifest.layer_count != expected_layers {
        return Err(Qwen3_5ArtifactError::InvalidNeuralEnginePrefillSidecar {
            description: format!(
                "manifest layer_count ({}) does not match model config ({expected_layers})",
                sidecar.manifest.layer_count
            ),
        }
        .into());
    }
    if let Some(mixer_out) = sidecar.manifest.mixer_out.as_ref() {
        let expected_input = config.linear_value_dimension() as usize;
        let expected_output = config.hidden_size() as usize;
        let expected_full_attn_input =
            (config.query_head_count() as usize).saturating_mul(config.head_dimension() as usize);
        if mixer_out.input_channels != expected_input
            || mixer_out.input_channels != expected_full_attn_input
            || mixer_out.output_channels != expected_output
        {
            return Err(Qwen3_5ArtifactError::InvalidNeuralEnginePrefillSidecar {
                description: format!(
                    "manifest mixer_out shape ({} -> {}) does not match model mixer geometry ({expected_input}/{expected_full_attn_input} -> {expected_output})",
                    mixer_out.input_channels, mixer_out.output_channels
                ),
            }
            .into());
        }
    }
    Ok(Some(sidecar))
}

fn combine_sidecar_payload_and_revision(
    safetensors_payload_bytes: u64,
    base_revision: String,
    ane_vision_sidecar: Option<
        &artifact_validation::qwen_ane_manifests::ValidatedQwenAneVisionSidecar,
    >,
    ane_prefill_sidecar: Option<
        &artifact_validation::qwen_ane_manifests::ValidatedQwenAnePrefillSidecar,
    >,
) -> Result<(u64, String), Qwen3_5ArtifactValidationError> {
    let mut total_payload_bytes = safetensors_payload_bytes;
    let mut revision = base_revision;
    if let Some(sidecar) = ane_vision_sidecar {
        total_payload_bytes = total_payload_bytes
            .checked_add(sidecar.sidecar_payload_bytes)
            .ok_or(ArtifactValidationError::TensorPayloadSizeOverflow)?;
        revision =
            artifact_validation::qwen_ane_manifests::QwenAneVisionManifest::revision_with_manifest_digest(
                &revision,
                &sidecar.manifest_sha256,
            );
    }
    if let Some(sidecar) = ane_prefill_sidecar {
        total_payload_bytes = total_payload_bytes
            .checked_add(sidecar.sidecar_payload_bytes)
            .ok_or(ArtifactValidationError::TensorPayloadSizeOverflow)?;
        revision = artifact_validation::qwen_ane_manifests::QwenAnePrefillManifest::revision_with_manifest_digest(
            &revision,
            &sidecar.manifest_sha256,
        );
    }
    Ok((total_payload_bytes, revision))
}

/// The validated core configuration triple every artifact carries: the parsed
/// text configuration, the optional vision configuration, and the
/// revision hash derived from the exact config bytes (so `astro_ssd_prompt_cache` blocks
/// invalidate when the config changes).
struct ParsedArtifactConfig {
    config: Qwen3_5Config,
    vision_config: Option<Qwen3_5VisionConfig>,
    revision: String,
}

/// Validates and parses the core config files: the always-required trio
/// (config, shard index, tokenizer) plus the optional optiq metadata and
/// generation config when their files exist, then the config document and
/// optional vision document themselves, cross-checking optiq metadata
/// against the parsed config when present.
fn validated_core_required_files(
    model_directory: &Path,
) -> Result<HashMap<String, ValidatedRequiredFile>, Qwen3_5ArtifactValidationError> {
    let mut extra_profiles = Vec::new();
    register_optional_optiq_metadata(&mut extra_profiles, model_directory);
    Ok(
        qwen_format::artifacts::validate_sharded_qwen_required_files(
            model_directory,
            &extra_profiles,
        )?,
    )
}

fn parsed_artifact_config(
    required_files: &HashMap<String, ValidatedRequiredFile>,
) -> Result<ParsedArtifactConfig, Qwen3_5ArtifactValidationError> {
    // Read config.json and derive the revision hash from its bytes.
    let config_bytes = captured_required_file_bytes(required_files, "config.json")?;
    let revision = derive_revision_from_config_bytes(config_bytes);

    let config = Qwen3_5Config::from_json_bytes(config_bytes)?;
    let vision_config = Qwen3_5VisionConfig::from_optional_json_bytes(config_bytes)?;

    validate_optional_optiq_metadata(required_files, &config)?;
    Ok(ParsedArtifactConfig {
        config,
        vision_config,
        revision,
    })
}

/// A cause-preserving failure while validating the complete Qwen3.5 artifact.
#[derive(Debug, Error)]
pub enum Qwen3_5ArtifactValidationError {
    #[error("Qwen3.5 file or safetensors validation failed: {0}")]
    Artifact(#[from] ArtifactValidationError),
    #[error("Qwen3.5 config validation failed")]
    Config(#[from] Qwen3_5ConfigError),
    #[error("Qwen3.5 OptiQ metadata validation failed")]
    OptiQMetadata(#[from] OptiQMetadataError),
    #[error("Qwen3.5 shard-index validation failed")]
    Qwen3_5ShardIndex(#[from] Qwen3_5ArtifactError),
}

impl Qwen3_5ArtifactValidationError {
    /// Returns a bounded explanation suitable for a public model-load error.
    #[must_use]
    pub fn public_failure_reason(&self) -> String {
        match self {
            Self::Artifact(validation_error) => bound_public_qwen3_5_failure_reason(format!(
                "Qwen3.5 artifact validation failed: {}",
                validation_error.public_failure_reason()
            )),
            Self::Config(config_error) => {
                format!("Qwen3.5 config validation failed: {config_error}")
            }
            Self::OptiQMetadata(metadata_error) => {
                format!("Qwen3.5 OptiQ metadata validation failed: {metadata_error}")
            }
            Self::Qwen3_5ShardIndex(shard_index_error) => {
                format!("Qwen3.5 shard-index validation failed: {shard_index_error}")
            }
        }
    }
}

fn bound_public_qwen3_5_failure_reason(unbounded_reason: String) -> String {
    const MAX_PUBLIC_REASON_CHARACTERS: usize = 512;
    let mut bounded_reason = unbounded_reason
        .replace(['/', '\\'], "_")
        .chars()
        .take(MAX_PUBLIC_REASON_CHARACTERS)
        .collect::<String>();
    if unbounded_reason.chars().count() > MAX_PUBLIC_REASON_CHARACTERS {
        bounded_reason.pop();
        bounded_reason.push('…');
    }
    bounded_reason
}
