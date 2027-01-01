//! Shared payload-geometry composition for validated sparse Qwen checkpoints.

use engine_core::expert_paging::QuantizedExpertLayerPlan;
use engine_core::memory::{
    MeasuredExpertLayerPayload, ModelMemoryGeometry, ModelMemoryGeometryError,
    model_memory_geometry_from_measured_layer_facts,
};

use crate::configuration::{Qwen3_5Config, Qwen3_5FeedForwardArchitecture};

/// Why disk-only RAM measurements could not be composed for a Qwen artifact.
#[derive(Clone, Copy, Debug, Eq, thiserror::Error, PartialEq)]
pub enum QwenMemoryGeometryError {
    #[error("this Qwen artifact has no sparse expert payload")]
    NotSparseMixtureOfExperts,
    #[error("expert payload accounting overflowed")]
    ExpertPayloadOverflow,
}

/// Computes disk-only MoE payload geometry from parsed expert layer plans.
pub fn measure_qwen_moe_memory_geometry(
    config: &Qwen3_5Config,
    layer_plans: &[QuantizedExpertLayerPlan],
    resident_text_payload_bytes: u64,
) -> Result<ModelMemoryGeometry, QwenMemoryGeometryError> {
    if config.feed_forward_architecture() != Qwen3_5FeedForwardArchitecture::MixtureOfExperts {
        return Err(QwenMemoryGeometryError::NotSparseMixtureOfExperts);
    }
    let measured_layers = layer_plans
        .iter()
        .map(|layer_plan| {
            Ok(MeasuredExpertLayerPayload::new(
                layer_plan
                    .complete_expert_payload_byte_count()
                    .map_err(|_| QwenMemoryGeometryError::ExpertPayloadOverflow)?,
                layer_plan.expert_capacity,
            ))
        })
        .collect::<Result<Vec<_>, QwenMemoryGeometryError>>()?;
    model_memory_geometry_from_measured_layer_facts(
        &measured_layers,
        resident_text_payload_bytes,
        usize::try_from(config.experts_per_token()).unwrap_or(usize::MAX),
    )
    .map_err(|error| match error {
        ModelMemoryGeometryError::NotSparseMixtureOfExperts => {
            QwenMemoryGeometryError::NotSparseMixtureOfExperts
        }
        ModelMemoryGeometryError::ExpertPayloadOverflow => {
            QwenMemoryGeometryError::ExpertPayloadOverflow
        }
    })
}
