//! Serves a layer whose table does not hold the whole layer.
//!
//! A multi-token chunk streams the union of the experts it routes to. A
//! reply token classifies how much of its route the table holds and takes
//! the cheapest way: missing experts read straight into the table, a mixed
//! route, a table hit, or a stream.

use mlx_bridge::MlxArray;

use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::{PerformanceAttribution, PerformanceCounter};
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_text::model::Qwen3_5MoEPagedExecutionMode;
use crate::qwen3_5_text::model::routed_layer_input::RoutedLayerInput;

impl Qwen3_5Model {
    /// Serves a table miss: a multi-token chunk streams its routed-expert
    /// union; a reply token is served by `dispatch_reply_token_miss`.
    pub(in crate::qwen3_5_text::model) fn dispatch_miss_route(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        expert_capacity: usize,
        selected_expert_ids: &[usize],
        routed_expert_ids: &[usize],
        paged_execution_mode: Qwen3_5MoEPagedExecutionMode,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        performance_attribution.record_counter(
            PerformanceCounter::RetainedRouteAssignmentMissCount,
            u64::try_from(selected_expert_ids.len()).unwrap_or(u64::MAX),
        );
        if self
            .paged_forward_missing_route_collector
            .serves_misses_as_reply_tokens(routed_layer_input.token_count)
        {
            return self.dispatch_reply_token_miss(
                routed_layer_input,
                expert_capacity,
                selected_expert_ids,
                routed_expert_ids,
                paged_execution_mode,
                performance_attribution,
            );
        }
        // Multi-token chunks stream the chunk's routed-expert union, not the
        // complete layer: the union is bounded by chunk tokens × experts per
        // token, which for every chunk smaller than expert_capacity ÷ experts
        // per token is a fraction of the complete layer's read and decode
        // work. The union page stays operation-local (warm tables fill from
        // decode tokens), and the forward admission reserves the same union
        // bound (issue #1422).
        let (packed_weights, packed_manifest) = self.stream_operation_local_routed_experts(
            routed_layer_input.expert_pager,
            routed_layer_input.layer_index,
            routed_layer_input.token_count,
            routed_expert_ids,
            paged_execution_mode == Qwen3_5MoEPagedExecutionMode::ProductionDefault,
            performance_attribution,
        )?;
        self.forward_moe_paged_with_performance_attribution(
            routed_layer_input,
            &packed_weights,
            &packed_manifest,
            routed_expert_ids,
            performance_attribution,
        )
    }

    /// Serves one reply token on a layer not held whole. Issue #373: warm-table
    /// coverage is classified before dispatch, so each cost stays measurable
    /// and picks the way: missing experts read straight into the table when
    /// it can take them (the route is then a table hit); otherwise a route
    /// partly in the table is served mixed, a route wholly in it from
    /// retained memory, and a route wholly outside it streams.
    fn dispatch_reply_token_miss(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        expert_capacity: usize,
        selected_expert_ids: &[usize],
        routed_expert_ids: &[usize],
        paged_execution_mode: Qwen3_5MoEPagedExecutionMode,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let expert_pager = routed_layer_input.expert_pager;
        let layer_index = routed_layer_input.layer_index;
        let selected_indices = routed_layer_input.selected_indices;
        let production_default_paging =
            paged_execution_mode == Qwen3_5MoEPagedExecutionMode::ProductionDefault;
        let route_coverage = self.record_decode_route_coverage(
            layer_index,
            routed_expert_ids,
            performance_attribution,
        );
        let route_has_misses = !route_coverage.missing_expert_ids.is_empty();
        // With the misses read into the table there is no page loaded and
        // nothing to copy afterwards.
        let misses_were_fetched_into_table = route_has_misses
            && self.fetch_decode_misses_into_table(
                expert_pager,
                layer_index,
                &route_coverage,
                production_default_paging,
                performance_attribution,
            )?;
        if route_has_misses
            && !misses_were_fetched_into_table
            && serves_one_row_partly_from_its_table(
                selected_indices,
                &route_coverage.retained_expert_ids,
            )
        {
            // Mixed serving: serve the covered assignments from retained RAM
            // and stream only the missing experts.
            return self.forward_moe_mixed_decode_route_with_performance_attribution(
                routed_layer_input,
                selected_expert_ids,
                &route_coverage,
                expert_capacity,
                paged_execution_mode,
                performance_attribution,
            );
        }
        self.dispatch_table_or_streamed_reply_miss(
            routed_layer_input,
            expert_capacity,
            routed_expert_ids,
            production_default_paging,
            performance_attribution,
        )
    }

    /// Serves a reply miss from the persistent `astro_expert_cache` table when
    /// it now covers every routed expert — using the same fused MoE kernel path
    /// as in-graph and optimistic serving — or streams an operation-local page
    /// covering the routed union.
    fn dispatch_table_or_streamed_reply_miss(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        expert_capacity: usize,
        routed_expert_ids: &[usize],
        production_default_paging: bool,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some((packed_weights, packed_manifest)) = self.hot_expert_partial_page(
            routed_layer_input.layer_index,
            expert_capacity,
            routed_expert_ids,
            performance_attribution,
        ) {
            return self.forward_moe_persistent_table_with_performance_attribution(
                routed_layer_input,
                &packed_weights,
                &packed_manifest,
                routed_expert_ids,
                performance_attribution,
            );
        }
        let (packed_weights, packed_manifest) = self.stream_operation_local_routed_experts(
            routed_layer_input.expert_pager,
            routed_layer_input.layer_index,
            // `[1, rows, experts per token]`: one row for a reply
            // token, several for a verified drafted block.
            routed_layer_input.selected_indices.shape()[1],
            routed_expert_ids,
            production_default_paging,
            performance_attribution,
        )?;
        // The page covers exactly the routed union, so the gather remap uses
        // the routed expert ids.
        self.forward_moe_paged_with_performance_attribution(
            routed_layer_input,
            &packed_weights,
            &packed_manifest,
            routed_expert_ids,
            performance_attribution,
        )
    }
}

/// Whether a route its table could not take is served mixed: the experts
/// the table holds from memory, the rest streamed. Mixed serving orders one
/// row's assignments, so the rows of a drafted forward (which reach here
/// only when a lookup refused and the forward is run again) stream their
/// routed union instead.
fn serves_one_row_partly_from_its_table(
    selected_indices: &MlxArray,
    retained_expert_ids: &[usize],
) -> bool {
    selected_indices.shape().get(1) == Some(&1) && !retained_expert_ids.is_empty()
}
