//! Qwen3.5 adapter over `astro_expert_cache::table_serving::DeferredExpertDemandCollector`.

use mlx_bridge::MlxArray;

pub use ::astro_expert_cache::table_serving::{
    DeferredExpertDemandCollector, PendingLayerRoute, count_distinct_routed_experts,
};

use crate::qwen3_5_text::PerformanceAttribution;
use crate::qwen3_5_text::model::Qwen3_5Model;

impl Qwen3_5Model {
    /// Queues one on-device seated layer's route for demand recording after
    /// the forward's completion evaluation.
    pub(in crate::qwen3_5_text::model) fn defer_expert_demand(
        &self,
        layer_index: usize,
        expert_capacity: usize,
        selected_indices: &MlxArray,
    ) {
        let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() else {
            return;
        };
        let prefill_demand_assignment_weight = astro_expert_cache
            .borrow()
            .prefill_demand_assignment_weight();
        let host_readable_route =
            self.route_readable_without_a_further_evaluation(selected_indices);
        self.deferred_expert_demand.borrow_mut().retain_layer_route(
            layer_index,
            expert_capacity,
            host_readable_route.as_ref().unwrap_or(selected_indices),
            prefill_demand_assignment_weight,
        );
    }

    /// A route of several rows is a strided view of the router's partition,
    /// and copying a view to the host first evaluates a contiguous copy of
    /// it. Built here, the copy joins the forward's one evaluation.
    fn route_readable_without_a_further_evaluation(
        &self,
        selected_indices: &MlxArray,
    ) -> Option<MlxArray> {
        let assignments_per_row = selected_indices.shape().last().copied().unwrap_or(0) as usize;
        if selected_indices.element_count() <= assignments_per_row {
            return None;
        }
        self.runtime
            .build_contiguous_row_major_copy(selected_indices)
            .ok()
    }

    /// Queues one route served wholly from a seated complete layer so its
    /// honest avoided bytes are credited after the completion evaluation.
    pub(in crate::qwen3_5_text::model) fn defer_resident_layer_route(
        &self,
        layer_index: usize,
        expert_capacity: usize,
        selected_indices: &MlxArray,
        resident_layer_payload_byte_count: u64,
    ) {
        let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() else {
            return;
        };
        let prefill_demand_assignment_weight = astro_expert_cache
            .borrow()
            .prefill_demand_assignment_weight();
        let host_readable_route =
            self.route_readable_without_a_further_evaluation(selected_indices);
        self.deferred_expert_demand
            .borrow_mut()
            .retain_resident_layer_route(
                layer_index,
                expert_capacity,
                host_readable_route.as_ref().unwrap_or(selected_indices),
                resident_layer_payload_byte_count,
                prefill_demand_assignment_weight,
            );
    }

    /// Records every queued route into the warm table's demand counts and
    /// credits any owed bytes avoided relative to a read with no
    /// `astro_expert_cache`.
    pub fn record_deferred_expert_demand(
        &self,
        performance_attribution: &mut PerformanceAttribution,
    ) {
        let pending_layer_routes = self
            .deferred_expert_demand
            .borrow_mut()
            .take_pending_layer_routes();
        self.record_pending_layer_routes(pending_layer_routes, performance_attribution);
    }

    /// Records a previously drained batch of already-evaluated layer routes
    /// into `astro_expert_cache` demand counts without waiting on newer routes
    /// queued for a subsequent layer.
    pub(in crate::qwen3_5_text::model) fn record_pending_layer_routes(
        &self,
        pending_layer_routes: Vec<PendingLayerRoute>,
        performance_attribution: &mut PerformanceAttribution,
    ) {
        if pending_layer_routes.is_empty() {
            return;
        }
        let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() else {
            return;
        };
        for pending_layer_route in pending_layer_routes {
            match pending_layer_route.selected_indices.to_vec_u32() {
                Ok(raw_expert_ids) => {
                    let selected_expert_ids: Vec<usize> = raw_expert_ids
                        .into_iter()
                        .map(|expert_id| expert_id as usize)
                        .collect();
                    astro_expert_cache
                        .borrow_mut()
                        .record_expert_demand_at_prefill_weight(
                            pending_layer_route.layer_index,
                            pending_layer_route.expert_capacity,
                            &selected_expert_ids,
                            pending_layer_route.prefill_demand_assignment_weight,
                        );
                    self.record_owed_resident_route_avoided_bytes(
                        &pending_layer_route,
                        &selected_expert_ids,
                        performance_attribution,
                    );
                }
                Err(copy_error) => {
                    tracing::warn!(
                        layer_index = pending_layer_route.layer_index,
                        error = %copy_error,
                        "deferred expert demand could not copy the route; layer demand stays unrecorded"
                    );
                }
            }
        }
    }

    fn record_owed_resident_route_avoided_bytes(
        &self,
        pending_layer_route: &PendingLayerRoute,
        selected_expert_ids: &[usize],
        performance_attribution: &mut PerformanceAttribution,
    ) {
        let Some(resident_layer_payload_byte_count) =
            pending_layer_route.resident_layer_payload_byte_count
        else {
            return;
        };
        let distinct_routed_expert_count =
            count_distinct_routed_experts(selected_expert_ids, pending_layer_route.expert_capacity);
        self.record_avoided_resident_route(
            distinct_routed_expert_count,
            resident_layer_payload_byte_count,
            pending_layer_route.expert_capacity,
            performance_attribution,
        );
    }
}

#[cfg(test)]
#[path = "deferred_expert_demand_tests.rs"]
mod deferred_expert_demand_tests;
