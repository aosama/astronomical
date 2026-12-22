//! Sparse routing selects retained experts or SSD streaming.
//!
//! # One token's journey through this dispatch
//!
//! This file and `miss_route_dispatch.rs` are the whole SSD-paging decision
//! tree: outcomes 1 and 2 (a layer held whole) are served here, outcomes 3 to
//! 5 (a layer not held whole) there. Every outcome names the serving function
//! it lands in, so a reader can trace any layer's forward from here without
//! hunting across directories:
//!
//! 1. **Seated complete layer, page multiplies without a transient decode** —
//!    affine or bfloat16 pages for any chunk, codebook pages for a single
//!    decode token with the fused kernel. The whole layer is served from the
//!    warm slot tables with the route remapped on-device: zero host copies,
//!    zero SSD reads, and demand recorded after the forward's single
//!    completion wait (`deferred_expert_demand.rs`).
//! 2. **Seated complete codebook layer that would decode the table** — the
//!    chunk's routed union is gathered as a subset of the seated layer
//!    (`routed_subset_of_astro_expert_cache_page`, this file's sibling `expert_reuse.rs`).
//! 3. **Multi-token miss (prefill chunk)** — the chunk's routed-expert union is
//!    streamed from SSD as an operation-local page
//!    (`stream_operation_local_routed_experts` in `expert_reuse.rs`; loading in
//!    `expert_streaming/expert_pager/expert_page_streaming.rs`).
//! 4. **Single-token miss, mixed coverage** — some routed experts are warm,
//!    some are not: covered assignments are served from the slot tables and
//!    only the missing experts stream from SSD
//!    (`forward_moe_mixed_decode_route_with_performance_attribution` in
//!    `mixed_decode_execution.rs`, built on
//!    `astro_expert_cache_plus_streamed_page_route.rs`).
//!    Before either single-token outcome, missing experts are read from
//!    storage straight into the layer's table when it can take them
//!    (`direct_expert_fetch.rs`); the route is then outcome 5.
//! 5. **Single-token miss, fully warm** — the astro expert cache hit serves the
//!    whole routed set from RAM (`hot_expert_partial_page` in
//!    `expert_reuse.rs`); a total miss falls through to outcome 3's streaming.
//!
//! A reply token may skip the host route of outcomes 4 and 5 altogether: a
//! layer held in part is then served from its table with a lookup inside
//! the token's graph, which reads the missing experts into the table itself
//! (`dispatch_in_graph_table_page` in `in_graph_table_serving.rs`), and the
//! token stays one evaluation.
//!
//! The warm tables themselves live in
//! `expert_streaming/astro_expert_cache.rs`; the byte plans and the
//! bounded SSD reader are family-neutral under `crate::expert_paging` and
//! `runtime-integration`'s safetensors module.

use mlx_bridge::MlxArray;

use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::{PerformanceAttribution, PerformanceCounter, PerformanceOperation};
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_text::expert_streaming::expert_pager::Qwen3_5ExpertPager;
use crate::qwen3_5_text::model::Qwen3_5MoEPagedExecutionMode;
use crate::qwen3_5_text::model::expert_reuse::ExpertPageDisposition;
use crate::qwen3_5_text::model::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;
use crate::qwen3_5_text::model::routed_layer_input::RoutedLayerInput;

impl Qwen3_5Model {
    /// Routes once, then selects contiguous resident arrays or native paging.
    // Paged execution inputs stay explicit rather than introducing a parameter facade.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_qwen3_5_moe(
        &self,
        hidden_states: &MlxArray,
        mixture_of_experts_weights: &Qwen3_5MoEFeedForwardWeights,
        expert_pager: &Qwen3_5ExpertPager,
        layer_index: usize,
        should_use_compiled_elementwise_graphs: bool,
        paged_execution_mode: Qwen3_5MoEPagedExecutionMode,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let token_count = paged_token_count(&hidden_states.shape())?;
        let should_use_loaded_model_mode = matches!(
            paged_execution_mode,
            Qwen3_5MoEPagedExecutionMode::ProductionDefault
        );
        if let Some(handled) = self.try_forward_resident_moe_fused(
            should_use_loaded_model_mode,
            hidden_states,
            mixture_of_experts_weights,
            expert_pager,
            layer_index,
            token_count,
            performance_attribution,
        )? {
            return Ok(handled);
        }
        self.forward_routed_qwen3_5_moe(
            hidden_states,
            mixture_of_experts_weights,
            expert_pager,
            layer_index,
            token_count,
            should_use_loaded_model_mode,
            should_use_compiled_elementwise_graphs,
            paged_execution_mode,
            performance_attribution,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_routed_qwen3_5_moe(
        &self,
        hidden_states: &MlxArray,
        mixture_of_experts_weights: &Qwen3_5MoEFeedForwardWeights,
        expert_pager: &Qwen3_5ExpertPager,
        layer_index: usize,
        token_count: i32,
        should_use_loaded_model_mode: bool,
        should_use_compiled_elementwise_graphs: bool,
        paged_execution_mode: Qwen3_5MoEPagedExecutionMode,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let (selected_indices, selected_scores) = performance_attribution.measure_operation(
            PerformanceOperation::PagedRouterGraphConstruction,
            |_performance_attribution| {
                self.routed_expert_selection(hidden_states, mixture_of_experts_weights)
            },
        )?;

        let routed_layer_input = RoutedLayerInput {
            expert_pager,
            layer_index,
            token_count,
            selected_indices: &selected_indices,
            selected_scores: &selected_scores,
            mixture_of_experts_weights,
            hidden_states,
            should_use_compiled_elementwise_graphs,
        };
        self.retain_decode_route_if_observed(
            should_use_loaded_model_mode,
            token_count,
            layer_index,
            &selected_indices,
            performance_attribution.is_enabled(),
        );
        if should_use_loaded_model_mode
            && let Some(handled) =
                self.dispatch_without_host_route(&routed_layer_input, performance_attribution)?
        {
            return Ok(handled);
        }

        let selected_expert_ids = self.materialize_selected_route(
            should_use_loaded_model_mode,
            token_count,
            &selected_indices,
            performance_attribution,
        )?;
        let sorted_unique_expert_ids = selected_expert_ids.as_ref().map(|selected_expert_ids| {
            let mut routed_expert_ids = selected_expert_ids.clone();
            routed_expert_ids.sort_unstable();
            routed_expert_ids.dedup();
            routed_expert_ids
        });
        if should_use_loaded_model_mode
            && let Some(selected_expert_ids) = selected_expert_ids.as_ref()
            && let Some(routed_expert_ids) = sorted_unique_expert_ids.as_ref()
            && self.astro_expert_cache.is_some()
            && let Some(handled) = self.dispatch_routed_disposition(
                &routed_layer_input,
                self.fused_jangtq2_gathered_projection_kernel.is_some(),
                selected_expert_ids,
                routed_expert_ids,
                paged_execution_mode,
                performance_attribution,
            )?
        {
            return Ok(handled);
        }

        self.forward_unhandled_route(
            &routed_layer_input,
            paged_execution_mode,
            sorted_unique_expert_ids.as_deref(),
            performance_attribution,
        )
    }

    /// Fused 3-launch (1..3 rows) or 4-launch (4..16 rows) MoE decode/verify
    /// fast path for a seated complete resident expert layer whose slot map is
    /// identity. Returns `Ok(None)` when any precondition is unmet so the
    /// composed routing + paged dispatch runs unchanged.
    #[allow(clippy::too_many_arguments)]
    fn try_forward_resident_moe_fused(
        &self,
        should_use_loaded_model_mode: bool,
        hidden_states: &MlxArray,
        mixture_of_experts_weights: &Qwen3_5MoEFeedForwardWeights,
        expert_pager: &Qwen3_5ExpertPager,
        layer_index: usize,
        token_count: i32,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        if !should_use_loaded_model_mode
            || token_count
                > crate::qwen3_5_core::model_math::fused_moe_decode::FUSED_MOE_MAX_WINDOW_ROWS
        {
            return Ok(None);
        }
        let Some(fused_kernels) = self.optional_accelerators.fused_moe_decode_kernels.as_ref()
        else {
            return Ok(None);
        };
        if self.astro_expert_cache.is_none() {
            return Ok(None);
        }
        let expert_capacity = expert_pager.layer_plan(layer_index)?.expert_capacity;
        if !matches!(
            self.expert_page_disposition(layer_index, expert_capacity),
            ExpertPageDisposition::FullHit
        ) {
            return Ok(None);
        }
        let complete_expert_ids: Vec<usize> = (0..expert_capacity).collect();
        let Some((packed_weights, packed_manifest)) =
            self.astro_expert_cache_packed_page(layer_index, &complete_expert_ids, expert_capacity)
        else {
            return Ok(None);
        };
        if !packed_manifest
            .page_slot_by_global_expert_id
            .iter()
            .enumerate()
            .all(|(expert_id, &slot)| slot as usize == expert_id)
        {
            return Ok(None);
        }
        let Some(single_views) = packed_weights.retained_single_expert_views(&self.runtime)? else {
            return Ok(None);
        };
        let Some(fused_output) = fused_kernels.forward_resident_layer(
            &self.runtime,
            hidden_states,
            mixture_of_experts_weights,
            single_views,
            expert_capacity as i32,
            self.config.experts_per_token() as i32,
            self.config.normalizes_top_k_probabilities(),
        )?
        else {
            return Ok(None);
        };
        self.retain_decode_route_if_observed(
            true,
            token_count,
            layer_index,
            &fused_output.selected_indices,
            performance_attribution.is_enabled(),
        );
        performance_attribution.record_counter(
            PerformanceCounter::RetainedRouteAssignmentHitCount,
            u64::try_from(fused_output.selected_indices.element_count()).unwrap_or(u64::MAX),
        );
        self.account_resident_packed_full_hit(
            layer_index,
            expert_capacity,
            token_count,
            &fused_output.selected_indices,
            packed_manifest.payload_byte_count,
            performance_attribution,
        );
        Ok(Some(fused_output.output))
    }

    /// The ways that keep the route on the graphics processor, so the
    /// forward does not stop at this layer. `Ok(None)` when neither applies
    /// and the route has to reach the host.
    ///
    /// A seated complete layer whose page multiplies without a transient
    /// decode (affine or bfloat16 pages for any chunk, codebook pages for a
    /// decode token with the fused kernel) is served straight from the
    /// table with the route remapped on-device. No router indices reach
    /// the host and no routed-subset copy is gathered, so the forward keeps
    /// one graphics-processor wait instead of one per layer; at 40 layers
    /// the per-layer route copy cost decode about 20 ms per token. The
    /// route still feeds demand learning, deferred to the forward's single
    /// completion evaluation. Codebook pages that would decode the whole
    /// table fall through to the host-side route and decode only their
    /// routed union.
    fn dispatch_without_host_route(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        if routed_layer_input.token_count > 1
            && let Some(handled) = self
                .dispatch_complete_layer_page_in_hand(routed_layer_input, performance_attribution)?
        {
            return Ok(Some(handled));
        }
        if self.astro_expert_cache.is_none() {
            return Ok(None);
        }
        self.dispatch_table_page_without_host_route(
            routed_layer_input,
            self.fused_jangtq2_gathered_projection_kernel.is_some(),
            performance_attribution,
        )
    }

    /// Retains this decode token's route lazily for observation (issues
    /// #536/#542): the array stays lazy until the decode evaluation that
    /// materializes logits; finalization only copies host identifiers. The
    /// trunk-layer bound covers every decoder layer routed through this
    /// forward.
    fn retain_decode_route_if_observed(
        &self,
        should_use_loaded_model_mode: bool,
        token_count: i32,
        layer_index: usize,
        selected_indices: &MlxArray,
        attribution_enabled: bool,
    ) {
        if should_use_loaded_model_mode
            && token_count == 1
            && layer_index < self.config.layer_count() as usize
            && attribution_enabled
        {
            self.route_observation
                .borrow_mut()
                .retain_layer_route(layer_index, selected_indices);
        }
    }

    /// The retained-table fast path: a seated complete layer whose packed page
    /// multiplies the whole table without a transient decode is served from
    /// the table with the route remapped on-device. `Ok(None)` falls through
    /// to the routed-dispatch paths.
    pub(in crate::qwen3_5_text::model) fn dispatch_retained_full_hit_packed_page(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        decode_tokens_multiply_packed_pages: bool,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let RoutedLayerInput {
            expert_pager,
            layer_index,
            token_count,
            selected_indices,
            selected_scores,
            mixture_of_experts_weights,
            hidden_states,
            should_use_compiled_elementwise_graphs,
        } = *routed_layer_input;
        let expert_capacity = expert_pager.layer_plan(layer_index)?.expert_capacity;
        if !matches!(
            self.expert_page_disposition(layer_index, expert_capacity),
            ExpertPageDisposition::FullHit,
        ) {
            return Ok(None);
        }
        let complete_expert_ids: Vec<usize> = (0..expert_capacity).collect();
        if let Some((packed_weights, packed_manifest)) =
            self.astro_expert_cache_packed_page(layer_index, &complete_expert_ids, expert_capacity)
            && packed_weights.multiplies_complete_page_without_transient_decode(
                token_count,
                decode_tokens_multiply_packed_pages,
            )
        {
            performance_attribution.record_counter(
                PerformanceCounter::RetainedRouteAssignmentHitCount,
                u64::try_from(selected_indices.element_count()).unwrap_or(u64::MAX),
            );
            self.account_resident_packed_full_hit(
                layer_index,
                expert_capacity,
                token_count,
                selected_indices,
                packed_manifest.payload_byte_count,
                performance_attribution,
            );
            return Ok(Some(self.forward_moe_paged_with_performance_attribution(
                hidden_states,
                mixture_of_experts_weights,
                &packed_weights,
                &packed_manifest,
                selected_indices,
                &complete_expert_ids,
                selected_scores,
                should_use_compiled_elementwise_graphs,
                performance_attribution,
            )?));
        }
        Ok(None)
    }

    /// Materializes the routed expert ids on the host when the loaded-model
    /// mode needs them; decode tokens track their per-layer synchronization
    /// separately because materializing can evaluate pending MLX work.
    /// `Ok(None)` when the diagnostic modes run without host routes.
    fn materialize_selected_route(
        &self,
        should_use_loaded_model_mode: bool,
        token_count: i32,
        selected_indices: &MlxArray,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<Vec<usize>>, TextExecutionError> {
        if !should_use_loaded_model_mode {
            return Ok(None);
        }
        let selected_expert_ids = if token_count == 1 {
            // Streamed decode must know the exact route before loading its
            // weights. Materializing that route can evaluate pending MLX
            // work, so track this per-layer synchronization separately.
            performance_attribution.measure_operation(
                PerformanceOperation::DecodeExpertRouteHostMaterialization,
                |performance_attribution| {
                    self.copy_selected_expert_ids(selected_indices, Some(performance_attribution))
                },
            )?
        } else {
            self.copy_selected_expert_ids(selected_indices, None)?
        };
        Ok(Some(selected_expert_ids))
    }

    /// Records the routed demand on the retained tables and dispatches on the
    /// layer's page disposition; both dispositions are terminal here.
    fn dispatch_routed_disposition(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        decode_tokens_multiply_packed_pages: bool,
        selected_expert_ids: &[usize],
        routed_expert_ids: &[usize],
        paged_execution_mode: Qwen3_5MoEPagedExecutionMode,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let RoutedLayerInput {
            expert_pager,
            layer_index,
            ..
        } = *routed_layer_input;
        let expert_capacity = expert_pager.layer_plan(layer_index)?.expert_capacity;
        if let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() {
            astro_expert_cache.borrow_mut().record_expert_demand(
                layer_index,
                expert_capacity,
                selected_expert_ids,
            );
        }
        match self.expert_page_disposition(layer_index, expert_capacity) {
            ExpertPageDisposition::FullHit => Ok(Some(self.dispatch_full_hit_routed_page(
                routed_layer_input,
                expert_capacity,
                decode_tokens_multiply_packed_pages,
                selected_expert_ids,
                routed_expert_ids,
                performance_attribution,
            )?)),
            ExpertPageDisposition::Miss => Ok(Some(self.dispatch_miss_route(
                routed_layer_input,
                expert_capacity,
                selected_expert_ids,
                routed_expert_ids,
                paged_execution_mode,
                performance_attribution,
            )?)),
        }
    }

    /// Serves a full table hit from the seated layer: multi-token chunks
    /// decode exactly their routed union, decode tokens with the fused kernel
    /// decode the complete packed page.
    fn dispatch_full_hit_routed_page(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        expert_capacity: usize,
        decode_tokens_multiply_packed_pages: bool,
        selected_expert_ids: &[usize],
        routed_expert_ids: &[usize],
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let RoutedLayerInput {
            layer_index,
            token_count,
            selected_indices,
            selected_scores,
            mixture_of_experts_weights,
            hidden_states,
            should_use_compiled_elementwise_graphs,
            ..
        } = *routed_layer_input;
        performance_attribution.record_counter(
            PerformanceCounter::RetainedRouteAssignmentHitCount,
            u64::try_from(selected_expert_ids.len()).unwrap_or(u64::MAX),
        );
        if token_count > 1 || !decode_tokens_multiply_packed_pages {
            // A forward that decodes the page it multiplies gets
            // exactly its routed union of the seated layer.
            let (subset_weights, subset_manifest) = self
                .routed_subset_of_astro_expert_cache_page(
                    layer_index,
                    routed_expert_ids,
                    expert_capacity,
                )?
                .ok_or(TextExecutionError::InvalidInput {
                    description: "astro_expert_cache hit reported a page that vanished",
                })?;
            self.account_resident_subset_hit(
                token_count,
                routed_expert_ids.len(),
                subset_manifest.payload_byte_count,
                performance_attribution,
            );
            return self.forward_moe_paged_with_performance_attribution(
                hidden_states,
                mixture_of_experts_weights,
                &subset_weights,
                &subset_manifest,
                selected_indices,
                routed_expert_ids,
                selected_scores,
                should_use_compiled_elementwise_graphs,
                performance_attribution,
            );
        }
        let complete_expert_ids: Vec<usize> = (0..expert_capacity).collect();
        let (packed_weights, packed_manifest) = self
            .astro_expert_cache_packed_page(layer_index, &complete_expert_ids, expert_capacity)
            .ok_or(TextExecutionError::InvalidInput {
                description: "astro_expert_cache hit reported a page that vanished",
            })?;
        self.record_resident_layer_decode_hit(
            routed_expert_ids.len(),
            packed_manifest.payload_byte_count,
            expert_capacity,
            performance_attribution,
        );
        self.forward_moe_paged_with_performance_attribution(
            hidden_states,
            mixture_of_experts_weights,
            &packed_weights,
            &packed_manifest,
            selected_indices,
            &complete_expert_ids,
            selected_scores,
            should_use_compiled_elementwise_graphs,
            performance_attribution,
        )
    }

    /// Serves every route the retained fast paths declined: multi-token
    /// chunks pick their configured paging mode, decode tokens fall through
    /// to expert-store paging.
    fn forward_unhandled_route(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        paged_execution_mode: Qwen3_5MoEPagedExecutionMode,
        sorted_unique_expert_ids: Option<&[usize]>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let RoutedLayerInput {
            expert_pager,
            layer_index,
            token_count,
            selected_indices,
            selected_scores,
            mixture_of_experts_weights,
            hidden_states,
            should_use_compiled_elementwise_graphs,
        } = *routed_layer_input;
        if token_count > 1 {
            return match paged_execution_mode {
                Qwen3_5MoEPagedExecutionMode::ProductionDefault => self
                    .forward_moe_with_expert_store_paging(
                        hidden_states,
                        mixture_of_experts_weights,
                        expert_pager,
                        layer_index,
                        token_count,
                        selected_indices,
                        selected_scores,
                        should_use_compiled_elementwise_graphs,
                        paged_execution_mode,
                        sorted_unique_expert_ids,
                        performance_attribution,
                    ),
                Qwen3_5MoEPagedExecutionMode::CompactPromptDiagnostic => self
                    .forward_moe_with_direct_prefill_paging(
                        routed_layer_input,
                        performance_attribution,
                    ),
                Qwen3_5MoEPagedExecutionMode::TokenLocalDiagnostic => self
                    .forward_moe_with_per_token_paging(routed_layer_input, performance_attribution),
            };
        }
        self.forward_moe_with_expert_store_paging(
            hidden_states,
            mixture_of_experts_weights,
            expert_pager,
            layer_index,
            token_count,
            selected_indices,
            selected_scores,
            should_use_compiled_elementwise_graphs,
            paged_execution_mode,
            sorted_unique_expert_ids,
            performance_attribution,
        )
    }
}

/// Pure: the paged token count is the second-to-last shape dimension with the
/// hidden dimension trailing it; a single-dimension shape falls back to index
/// zero and an empty shape is invalid input.
fn paged_token_count(hidden_state_shape: &[i32]) -> Result<i32, TextExecutionError> {
    hidden_state_shape
        .get(hidden_state_shape.len().saturating_sub(2))
        .copied()
        .ok_or(TextExecutionError::InvalidInput {
            description: "paged MoE hidden states must include token and hidden dimensions",
        })
}

#[cfg(test)]
#[path = "forward_tests.rs"]
mod forward_tests;
