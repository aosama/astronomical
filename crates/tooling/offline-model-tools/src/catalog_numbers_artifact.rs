//! Disk-only validation and MoE memory-geometry measurement helpers for
//! `catalog-numbers`, reusing `qwen-format` without depending on `qwen35`.

use std::path::Path;

use artifact_validation::ArtifactValidationError;
use memory_policy::model_memory::ModelMemoryGeometry;
use qwen_format::artifacts::sharded_validation::validate_sharded_qwen_artifact_core;
use qwen_format::artifacts::{
    Qwen3_5ArtifactError, QwenMemoryGeometryError, ValidatedQwenArtifactCore,
    build_quantized_expert_layer_plans, measure_qwen_moe_memory_geometry,
};
use qwen_format::configuration::{Qwen3_5Config, Qwen3_5ConfigError};

const VALIDATION_MAXIMUM_OUTPUT_TOKENS: u32 = 4_096;

#[derive(Debug, thiserror::Error)]
enum CatalogArtifactError {
    #[error("{0}")]
    Artifact(#[from] ArtifactValidationError),
    #[error("{0}")]
    Config(#[from] Qwen3_5ConfigError),
    #[error("{0}")]
    ShardIndex(#[from] Qwen3_5ArtifactError),
}

pub(crate) fn validate_sharded_qwen_artifact(
    model_directory: &Path,
) -> Result<ValidatedQwenArtifactCore, String> {
    validate_sharded_qwen_artifact_core::<CatalogArtifactError>(
        model_directory,
        VALIDATION_MAXIMUM_OUTPUT_TOKENS,
        &[],
        |config_bytes, _| Ok(Qwen3_5Config::from_json_bytes(config_bytes)?),
    )
    .map_err(|err| err.to_string())
}

pub(crate) fn measure_moe_geometry(
    validated_artifact: &ValidatedQwenArtifactCore,
    model_directory: &Path,
) -> Result<ModelMemoryGeometry, String> {
    let shard_index = validated_artifact.shard_index();
    let weight_map: std::collections::HashMap<String, String> = shard_index
        .language_tensor_name_to_shard_file_name()
        .iter()
        .map(|(tensor_name, shard_name)| (tensor_name.clone(), shard_name.clone()))
        .collect();
    let stored_names: std::collections::HashMap<String, String> = shard_index
        .stored_tensor_names_by_canonical_name()
        .iter()
        .map(|(canonical, stored)| (canonical.clone(), stored.clone()))
        .collect();
    let layer_plans = build_quantized_expert_layer_plans(
        model_directory,
        &weight_map,
        &stored_names,
        validated_artifact.config(),
        usize::try_from(validated_artifact.config().layer_count())
            .map_err(|_| "layer_count does not fit in usize".to_owned())?,
    )
    .map_err(|err| format!("the expert layer plans could not be read: {err}"))?;
    let resident_bytes = validated_artifact
        .resident_text_weight_payload_bytes()
        .unwrap_or_else(|| validated_artifact.total_payload_bytes());
    measure_qwen_moe_memory_geometry(validated_artifact.config(), &layer_plans, resident_bytes)
        .map_err(|err| match err {
            QwenMemoryGeometryError::NotSparseMixtureOfExperts => {
                "catalog-numbers covers sparse mixture-of-experts artifacts only".to_owned()
            }
            QwenMemoryGeometryError::ExpertPayloadOverflow => {
                "the artifact's expert payload accounting overflowed".to_owned()
            }
        })
}
