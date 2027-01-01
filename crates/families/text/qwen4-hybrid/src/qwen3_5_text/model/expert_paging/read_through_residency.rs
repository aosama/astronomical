//! Streams missing experts, stores each one, and runs this forward from the astro expert cache.

use mlx_bridge::MlxArray;

use crate::qwen3_5_text::expert_streaming::expert_pager::{
    ExpertPagingError, Qwen3_5ExpertPager, Qwen3_5ExpertStreamingRequestShape,
    Qwen3_5PagedExpertWeights,
};
use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::{PerformanceAttribution, PerformanceOperation};
use engine_core::expert_paging::QuantizedExpertPageManifest;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_text::model::Qwen3_5MoEPagedExecutionMode;
use crate::qwen3_5_text::model::routed_layer_input::RoutedLayerInput;

impl Qwen3_5Model {
    pub(in crate::qwen3_5_text::model) fn forward_moe_with_expert_store_paging(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        paged_execution_mode: Qwen3_5MoEPagedExecutionMode,
        known_sorted_unique_expert_ids: Option<&[usize]>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let expert_pager = routed_layer_input.expert_pager;
        let layer_index = routed_layer_input.layer_index;
        let route_token_count = routed_layer_input.token_count;
        let copied_sorted_unique_expert_ids;
        let sorted_unique_expert_ids = match known_sorted_unique_expert_ids {
            Some(sorted_unique_expert_ids) => sorted_unique_expert_ids,
            None => {
                copied_sorted_unique_expert_ids =
                    self.copy_sorted_unique_expert_ids(routed_layer_input.selected_indices)?;
                &copied_sorted_unique_expert_ids
            }
        };
        if self.astro_expert_cache.is_some() {
            let (packed_weights, packed_manifest) = self.page_through_astro_expert_cache(
                expert_pager,
                layer_index,
                route_token_count,
                sorted_unique_expert_ids,
                paged_execution_mode,
                performance_attribution,
            )?;
            if let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() {
                astro_expert_cache.borrow_mut().record_expert_demand(
                    layer_index,
                    expert_pager.layer_plan(layer_index)?.expert_capacity,
                    sorted_unique_expert_ids,
                );
            }
            return self.forward_moe_paged_with_performance_attribution(
                routed_layer_input,
                &packed_weights,
                &packed_manifest,
                sorted_unique_expert_ids,
                performance_attribution,
            );
        }
        let (streamed_expert_weights, page_manifest) = self.stream_expert_page_from_storage(
            expert_pager,
            layer_index,
            sorted_unique_expert_ids,
            Qwen3_5ExpertStreamingRequestShape {
                route_token_count,
                routed_expert_count: sorted_unique_expert_ids.len(),
            },
            performance_attribution,
        )?;
        performance_attribution.measure_operation(
            PerformanceOperation::ExpertPagingDiagnosticLogging,
            |_performance_attribution| {
                tracing::debug!(
                    layer_index,
                    streamed_expert_count = sorted_unique_expert_ids.len(),
                    streamed_payload_bytes = page_manifest.payload_byte_count,
                    "streamed experts without a retained astro_expert_cache"
                );
                Ok::<(), ExpertPagingError>(())
            },
        )?;
        self.forward_moe_paged_with_performance_attribution(
            routed_layer_input,
            &streamed_expert_weights,
            &page_manifest,
            sorted_unique_expert_ids,
            performance_attribution,
        )
    }

    /// The page this forward multiplies when an `astro_expert_cache` exists:
    /// a multi-token chunk streams the complete layer, and a single token is
    /// served from the warm table when it holds every routed expert, or else
    /// streams the routed experts for this operation only.
    fn page_through_astro_expert_cache(
        &self,
        expert_pager: &Qwen3_5ExpertPager,
        layer_index: usize,
        route_token_count: i32,
        sorted_unique_expert_ids: &[usize],
        paged_execution_mode: Qwen3_5MoEPagedExecutionMode,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest), TextExecutionError> {
        let expert_capacity = expert_pager.layer_plan(layer_index)?.expert_capacity;
        if route_token_count > 1 {
            return self.stream_complete_expert_layer(
                expert_pager,
                layer_index,
                route_token_count,
                expert_capacity,
                sorted_unique_expert_ids.len(),
                paged_execution_mode == Qwen3_5MoEPagedExecutionMode::ProductionDefault,
                self.current_serving_phase(route_token_count),
                performance_attribution,
            );
        }
        // Single token: served from the warm table when it holds every routed
        // expert of this token, so no storage read happens for this layer
        // (issue #372); otherwise the routed experts stream for this
        // operation only.
        self.record_decode_route_coverage(
            layer_index,
            sorted_unique_expert_ids,
            performance_attribution,
        );
        match self.hot_expert_partial_page(
            layer_index,
            expert_capacity,
            sorted_unique_expert_ids,
            performance_attribution,
        ) {
            Some(packed_page) => Ok(packed_page),
            None => self.stream_operation_local_routed_experts(
                expert_pager,
                layer_index,
                route_token_count,
                sorted_unique_expert_ids,
                paged_execution_mode == Qwen3_5MoEPagedExecutionMode::ProductionDefault,
                performance_attribution,
            ),
        }
    }
}
