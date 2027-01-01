use std::collections::BTreeSet;
use std::path::Path;

use artifact_validation::qwen_ane_manifests::{
    QwenAneVisionManifest, ValidatedQwenAneVisionSidecar,
};

use super::vision_tensor_spec;
use super::{Qwen3_5ArtifactError, Qwen3_5Config, Qwen3_5ShardIndex, Qwen3_5VisionConfig};

/// Physical storage validated for a Qwen3.5 / Qwen4 visual tower.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum ValidatedVisionTowerStorage {
    Absent,
    EmbeddedInModelShards,
    SeparateSidecar,
    NeuralEngineSidecar(Box<ValidatedQwenAneVisionSidecar>),
}

impl ValidatedVisionTowerStorage {
    #[must_use]
    pub(super) const fn has_validated_vision_tower(&self) -> bool {
        !matches!(self, Self::Absent)
    }

    #[must_use]
    pub(super) const fn has_separate_sidecar(&self) -> bool {
        matches!(self, Self::SeparateSidecar)
    }

    #[must_use]
    pub(super) fn into_ane_vision_sidecar(self) -> Option<ValidatedQwenAneVisionSidecar> {
        match self {
            Self::NeuralEngineSidecar(sidecar) => Some(*sidecar),
            Self::Absent | Self::EmbeddedInModelShards | Self::SeparateSidecar => None,
        }
    }
}

/// Verifies visual tower storage for a directory-backed Qwen3.5 / Qwen4 artifact,
/// accepting either a pre-baked Apple Neural Engine vision sidecar
/// (`astronomical-ane-vision.json`) or safetensors vision tensors—never both.
pub(super) fn validate_vision_tower_inventory_with_directory(
    model_directory: &Path,
    shard_index: &Qwen3_5ShardIndex,
    vision_config: Option<&Qwen3_5VisionConfig>,
    qwen3_5_config: &Qwen3_5Config,
) -> Result<ValidatedVisionTowerStorage, Qwen3_5ArtifactError> {
    let ane_sidecar = QwenAneVisionManifest::read_optional_from_directory(model_directory)
        .map_err(
            |error| Qwen3_5ArtifactError::InvalidNeuralEngineVisionSidecar {
                description: error.to_string(),
            },
        )?;
    if let Some(sidecar) = ane_sidecar {
        if !shard_index
            .vision_tensor_name_to_shard_file_name()
            .is_empty()
        {
            return Err(Qwen3_5ArtifactError::MixedNeuralEngineVisionSidecar);
        }
        let vision_config = vision_config.ok_or(Qwen3_5ArtifactError::MissingVisionConfig)?;
        validate_ane_manifest_matches_vision_config(&sidecar.manifest, vision_config)?;
        return Ok(ValidatedVisionTowerStorage::NeuralEngineSidecar(Box::new(
            sidecar,
        )));
    }
    validate_vision_tower_inventory(shard_index, vision_config, qwen3_5_config)
}

/// Verifies that the shard index has either no visual tower or one complete tower.
pub(super) fn validate_vision_tower_inventory(
    shard_index: &Qwen3_5ShardIndex,
    vision_config: Option<&Qwen3_5VisionConfig>,
    qwen3_5_config: &Qwen3_5Config,
) -> Result<ValidatedVisionTowerStorage, Qwen3_5ArtifactError> {
    let vision_tensor_name_to_shard_file_name = shard_index.vision_tensor_name_to_shard_file_name();
    if vision_tensor_name_to_shard_file_name.is_empty() {
        return Ok(ValidatedVisionTowerStorage::Absent);
    }
    let vision_config = vision_config.ok_or(Qwen3_5ArtifactError::MissingVisionConfig)?;

    let expected_vision_tensor_names =
        vision_tensor_spec::qwen3_5_vision_tensor_profiles_for_model(
            vision_config,
            qwen3_5_config,
        )?
        .into_iter()
        .map(|tensor_profile| tensor_profile.name)
        .collect::<BTreeSet<_>>();
    let actual_vision_tensor_names = vision_tensor_name_to_shard_file_name
        .keys()
        .cloned()
        .collect::<BTreeSet<_>>();
    if let Some(unexpected_tensor_name) = actual_vision_tensor_names
        .difference(&expected_vision_tensor_names)
        .next()
    {
        return Err(Qwen3_5ArtifactError::UnexpectedVisionTensor {
            tensor_name: unexpected_tensor_name.clone(),
        });
    }
    if let Some(missing_tensor_name) = expected_vision_tensor_names
        .difference(&actual_vision_tensor_names)
        .next()
    {
        return Err(Qwen3_5ArtifactError::MissingVisionTensor {
            tensor_name: missing_tensor_name.clone(),
        });
    }

    let uses_separate_sidecar = vision_tensor_name_to_shard_file_name
        .values()
        .any(|shard_file_name| shard_index.is_vision_sidecar_file(shard_file_name));
    if uses_separate_sidecar {
        if let Some((tensor_name, shard_file_name)) = vision_tensor_name_to_shard_file_name
            .iter()
            .find(|(_, shard_file_name)| !shard_index.is_vision_sidecar_file(shard_file_name))
        {
            return Err(Qwen3_5ArtifactError::MixedVisionTensorStorage {
                tensor_name: tensor_name.clone(),
                shard_file_name: shard_file_name.clone(),
            });
        }
        return Ok(ValidatedVisionTowerStorage::SeparateSidecar);
    }

    for (tensor_name, shard_file_name) in vision_tensor_name_to_shard_file_name {
        if !shard_index
            .model_shard_file_names()
            .iter()
            .any(|language_shard_file_name| language_shard_file_name == shard_file_name)
        {
            return Err(Qwen3_5ArtifactError::VisionTensorOutsideModelShards {
                tensor_name: tensor_name.clone(),
                shard_file_name: shard_file_name.clone(),
            });
        }
    }
    Ok(ValidatedVisionTowerStorage::EmbeddedInModelShards)
}

fn validate_ane_manifest_matches_vision_config(
    manifest: &QwenAneVisionManifest,
    vision_config: &Qwen3_5VisionConfig,
) -> Result<(), Qwen3_5ArtifactError> {
    let grid_positions = manifest
        .position_embedding_grid_side
        .saturating_mul(manifest.position_embedding_grid_side);
    let checks = [
        ("depth", manifest.depth, vision_config.depth() as usize),
        (
            "hidden_channels",
            manifest.hidden_channels,
            vision_config.hidden_size() as usize,
        ),
        (
            "head_count",
            manifest.head_count,
            vision_config.head_count() as usize,
        ),
        (
            "logical_intermediate_channels",
            manifest.logical_intermediate_channels,
            vision_config.intermediate_size() as usize,
        ),
        (
            "in_channels",
            manifest.in_channels,
            vision_config.in_channels() as usize,
        ),
        (
            "patch_size",
            manifest.patch_size,
            vision_config.patch_size() as usize,
        ),
        (
            "spatial_merge_size",
            manifest.spatial_merge_size,
            vision_config.spatial_merge_size() as usize,
        ),
        (
            "temporal_patch_size",
            manifest.temporal_patch_size,
            vision_config.temporal_patch_size() as usize,
        ),
        (
            "output_channels",
            manifest.output_channels,
            vision_config.out_hidden_size() as usize,
        ),
        (
            "position_embedding_count",
            grid_positions,
            vision_config.position_embedding_count() as usize,
        ),
    ];
    for (field_name, manifest_value, config_value) in checks {
        if manifest_value != config_value {
            return Err(Qwen3_5ArtifactError::InvalidNeuralEngineVisionSidecar {
                description: format!(
                    "manifest {field_name} ({manifest_value}) does not match vision_config ({config_value})"
                ),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "vision_validation_tests.rs"]
mod tests;
