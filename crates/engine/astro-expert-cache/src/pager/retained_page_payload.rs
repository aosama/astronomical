//! Maps validated expert sources to the bytes one retained expert page holds,
//! and builds per-layer residency geometry records for the planner.

use engine_core::expert_paging::{ExpertManifestError, QuantizedExpertLayerPlan};
use engine_core::memory::residency::ExpertLayerGeometry;
use engine_core::memory::{ExpertLayerState, ExpertResidencyPlan};

/// Returns the packed source bytes of `selected_expert_count` experts from
/// `layer_plan`, mapping overflow into a caller-supplied error.
pub fn retained_expert_layer_page_payload_bytes<E>(
    layer_plan: &QuantizedExpertLayerPlan,
    selected_expert_count: usize,
    overflow_error: impl FnOnce() -> E,
) -> Result<u64, E>
where
    E: From<ExpertManifestError>,
{
    engine_core::memory::source_expert_page_payload_bytes(
        layer_plan.expert_payload_byte_count()?,
        selected_expert_count,
    )
    .ok_or_else(overflow_error)
}

/// Builds one [`ExpertLayerGeometry`] per sparse layer plan.
pub fn retained_expert_layer_geometries<E>(
    layer_plans: &[QuantizedExpertLayerPlan],
    experts_per_token: usize,
    overflow_error: impl Fn() -> E,
) -> Result<Vec<ExpertLayerGeometry>, E>
where
    E: From<ExpertManifestError>,
{
    layer_plans
        .iter()
        .enumerate()
        .map(|(layer_index, layer_plan)| {
            Ok(ExpertLayerGeometry {
                layer_index,
                complete_layer_payload_bytes: retained_expert_layer_page_payload_bytes(
                    layer_plan,
                    layer_plan.expert_capacity,
                    &overflow_error,
                )?,
                expert_payload_bytes: retained_expert_layer_page_payload_bytes(
                    layer_plan,
                    1,
                    &overflow_error,
                )?,
                expert_capacity: layer_plan.expert_capacity,
                experts_per_token,
            })
        })
        .collect()
}

/// Counts how many layers `residency_plan` assigns to `layer_state`.
#[must_use]
pub fn count_layers_in_state(
    residency_plan: &ExpertResidencyPlan,
    layer_state: ExpertLayerState,
) -> usize {
    let mut layer_count = 0;
    for planned_layer_state in &residency_plan.layer_states {
        if *planned_layer_state == layer_state {
            layer_count += 1;
        }
    }
    layer_count
}
