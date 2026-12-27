//! Artifact-side RAM-budget measurements for a validated Qwen3.5 artifact.
//!
//! This adapter reads SafeTensors headers through the existing expert-layer
//! planner and maps the plans into the measured layer facts that
//! `memory/model_memory_geometry.rs` consumes. The byte arithmetic itself is
//! owned by `memory`; this file only measures. It does not load weights onto
//! the GPU and does not invent gigabyte souvenirs.

use std::path::Path;

use thiserror::Error;

use crate::ModelMemoryGeometry;
use crate::artifacts::{Qwen3_5FeedForwardArchitecture, ValidatedQwen3_5Artifact};
use crate::memory::{
    MeasuredExpertLayerPayload, ModelMemoryGeometryError,
    model_memory_geometry_from_measured_layer_facts,
};
use engine_core::expert_paging::QuantizedExpertLayerPlan;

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

/// Returns payload geometry for one validated sparse Qwen3.5 artifact.
///
/// Startup placement is derived from the memory governor's own accounts once
/// the model loads and probes its MLX working buffers (issue #2679), so this
/// disk-only geometry carries payload sizes only and no separate static
/// gate/up-fusion reserve.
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
    let measured_layer_payloads = measured_layer_payloads(&layer_plans)?;
    let resident_text_payload_bytes = validated_artifact
        .resident_text_weight_payload_bytes()
        .unwrap_or_else(|| validated_artifact.total_payload_bytes());
    model_memory_geometry_from_measured_layer_facts(
        &measured_layer_payloads,
        resident_text_payload_bytes,
        usize::try_from(validated_artifact.config().experts_per_token()).unwrap_or(usize::MAX),
    )
    .map_err(map_composer_error)
}

fn measured_layer_payloads(
    layer_plans: &[QuantizedExpertLayerPlan],
) -> Result<Vec<MeasuredExpertLayerPayload>, Qwen3_5MemoryGeometryError> {
    layer_plans
        .iter()
        .map(|layer_plan| {
            Ok(MeasuredExpertLayerPayload::new(
                layer_plan
                    .complete_expert_payload_byte_count()
                    .map_err(|_| Qwen3_5MemoryGeometryError::ExpertPayloadOverflow)?,
                layer_plan.expert_capacity,
            ))
        })
        .collect()
}

fn map_composer_error(composer_error: ModelMemoryGeometryError) -> Qwen3_5MemoryGeometryError {
    match composer_error {
        ModelMemoryGeometryError::NotSparseMixtureOfExperts => {
            Qwen3_5MemoryGeometryError::NotSparseMixtureOfExperts
        }
        ModelMemoryGeometryError::ExpertPayloadOverflow => {
            Qwen3_5MemoryGeometryError::ExpertPayloadOverflow
        }
    }
}
