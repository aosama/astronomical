//! Expert demand evidence for layers whose route never reaches the host.
//!
//! A seated complete layer multiplies its table on the graphics processor with
//! the route remapped on-device, so the forward never copies router indices to
//! the host for it. Demand learning still needs those routes, so the route
//! array is retained lazily here, joins the forward's single completion
//! evaluation as an extra root, and is recorded afterwards as a plain host
//! copy of already-computed identifiers.

use mlx_bridge::MlxArray;

/// One seated layer's lazily retained route awaiting demand recording. When
/// `resident_layer_payload_byte_count` is set, the route was served entirely
/// from a seated complete layer and the honest read with no `astro_expert_cache`
/// that it avoided is still owed to both byte ledgers once the distinct routed
/// union is known.
#[derive(Debug)]
pub struct PendingLayerRoute {
    pub layer_index: usize,
    pub expert_capacity: usize,
    pub selected_indices: MlxArray,
    pub resident_layer_payload_byte_count: Option<u64>,
    /// The prompt-demand weight in force when the route was built, which
    /// may have moved on by the time the route is recorded.
    pub prefill_demand_assignment_weight: u64,
}

/// Model-owned routes of on-device seated layers for the forward in flight.
#[derive(Debug, Default)]
pub struct DeferredExpertDemandCollector {
    pending_layer_routes: Vec<PendingLayerRoute>,
}

impl DeferredExpertDemandCollector {
    /// Retains one layer's route without evaluating it. A failed retain leaves
    /// that layer's demand unrecorded instead of failing the forward, because
    /// demand is planning evidence, never part of the generated output.
    pub fn retain_layer_route(
        &mut self,
        layer_index: usize,
        expert_capacity: usize,
        selected_indices: &MlxArray,
        prefill_demand_assignment_weight: u64,
    ) {
        self.retain_route_with_baseline(
            layer_index,
            expert_capacity,
            selected_indices,
            None,
            prefill_demand_assignment_weight,
        );
    }

    /// Retains one route that a seated complete layer served wholly from RAM,
    /// so its avoided bytes can be credited after the completion evaluation.
    pub fn retain_resident_layer_route(
        &mut self,
        layer_index: usize,
        expert_capacity: usize,
        selected_indices: &MlxArray,
        resident_layer_payload_byte_count: u64,
        prefill_demand_assignment_weight: u64,
    ) {
        self.retain_route_with_baseline(
            layer_index,
            expert_capacity,
            selected_indices,
            Some(resident_layer_payload_byte_count),
            prefill_demand_assignment_weight,
        );
    }

    fn retain_route_with_baseline(
        &mut self,
        layer_index: usize,
        expert_capacity: usize,
        selected_indices: &MlxArray,
        resident_layer_payload_byte_count: Option<u64>,
        prefill_demand_assignment_weight: u64,
    ) {
        match selected_indices.retain() {
            Ok(selected_indices) => self.pending_layer_routes.push(PendingLayerRoute {
                layer_index,
                expert_capacity,
                selected_indices,
                resident_layer_payload_byte_count,
                prefill_demand_assignment_weight,
            }),
            Err(retain_error) => {
                tracing::warn!(
                    layer_index,
                    error = %retain_error,
                    "deferred expert demand could not retain the selected indices; layer demand stays unrecorded"
                );
            }
        }
    }

    /// Borrows pending route arrays so they can join a completion evaluation.
    pub fn pending_route_array_refs(&self) -> impl Iterator<Item = &MlxArray> {
        self.pending_layer_routes
            .iter()
            .map(|pending_layer_route| &pending_layer_route.selected_indices)
    }

    #[must_use]
    pub fn pending_layer_count(&self) -> usize {
        self.pending_layer_routes.len()
    }

    pub fn discard_pending_layer_routes(&mut self) {
        self.pending_layer_routes.clear();
    }

    /// Takes every pending route, leaving the collector empty.
    pub fn take_pending_layer_routes(&mut self) -> Vec<PendingLayerRoute> {
        std::mem::take(&mut self.pending_layer_routes)
    }
}

/// Counts distinct expert identifiers in O(N) using a capacity-sized table,
/// avoiding an O(N log N) sort over tens of thousands of prompt assignments
/// after every layer. Out-of-range identifiers (only possible in synthetic
/// inputs) fall back to sorting just the overflow list.
#[must_use]
pub fn count_distinct_routed_experts(
    selected_expert_ids: &[usize],
    expert_capacity: usize,
) -> usize {
    let mut seen_expert = vec![false; expert_capacity];
    let mut distinct_count = 0usize;
    let mut overflow_expert_ids = Vec::new();
    for &expert_id in selected_expert_ids {
        if let Some(slot) = seen_expert.get_mut(expert_id) {
            if !*slot {
                *slot = true;
                distinct_count += 1;
            }
        } else {
            overflow_expert_ids.push(expert_id);
        }
    }
    if !overflow_expert_ids.is_empty() {
        overflow_expert_ids.sort_unstable();
        overflow_expert_ids.dedup();
        distinct_count += overflow_expert_ids.len();
    }
    distinct_count
}
