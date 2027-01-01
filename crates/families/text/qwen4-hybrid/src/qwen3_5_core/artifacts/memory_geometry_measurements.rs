//! Artifact-side RAM-budget measurements for a validated Qwen4 Hybrid artifact.

use std::path::Path;

use engine_core::memory::ModelMemoryGeometry;
use qwen_format::artifacts::{QwenMemoryGeometryError, measure_qwen_moe_memory_geometry};
use thiserror::Error;

use crate::qwen3_5_core::artifacts::{Qwen3_5FeedForwardArchitecture, ValidatedQwen3_5Artifact};

/// Why disk-only RAM measurements could not be composed for this artifact.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum Qwen3_5MemoryGeometryError {
    #[error("this Qwen3.5 artifact has no sparse expert payload")]
    NotSparseMixtureOfExperts,
    #[error("expert layer plans could not be read from the validated artifact")]
    ExpertLayerPlan,
    #[error("expert payload accounting overflowed")]
    ExpertPayloadOverflow,
}

/// Returns payload geometry for one validated sparse Qwen artifact.
pub fn model_memory_geometry_from_validated_artifact(
    validated_artifact: &ValidatedQwen3_5Artifact,
    model_directory: &Path,
) -> Result<ModelMemoryGeometry, Qwen3_5MemoryGeometryError> {
    if validated_artifact.config().feed_forward_architecture()
        != Qwen3_5FeedForwardArchitecture::MixtureOfExperts
    {
        return Err(Qwen3_5MemoryGeometryError::NotSparseMixtureOfExperts);
    }
    let layer_plans = super::atlas_expert_layer_plans::expert_layer_plans_for_validated_artifact(
        validated_artifact,
        model_directory,
    )
    .map_err(|_| Qwen3_5MemoryGeometryError::ExpertLayerPlan)?;
    let resident_text_payload_bytes = validated_artifact
        .resident_text_weight_payload_bytes()
        .unwrap_or_else(|| validated_artifact.total_payload_bytes());
    measure_qwen_moe_memory_geometry(
        validated_artifact.config(),
        &layer_plans,
        resident_text_payload_bytes,
    )
    .map_err(map_geometry_error)
}

fn map_geometry_error(error: QwenMemoryGeometryError) -> Qwen3_5MemoryGeometryError {
    match error {
        QwenMemoryGeometryError::NotSparseMixtureOfExperts => {
            Qwen3_5MemoryGeometryError::NotSparseMixtureOfExperts
        }
        QwenMemoryGeometryError::ExpertPayloadOverflow => {
            Qwen3_5MemoryGeometryError::ExpertPayloadOverflow
        }
    }
}
