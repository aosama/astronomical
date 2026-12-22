//! Reads the next streamed sparse layer while the graphics processor works.
//!
//! Expert pages are lazy MLX loads on the central processing unit stream, so a
//! streamed prefill layer used to read only after its router indices reached
//! the host: one pipeline drain plus one storage read per streamed layer per
//! chunk, with the graphics processor idle for the read. A multi-token chunk
//! large enough to route every expert reads the complete layer anyway, and the
//! complete page needs no route, so it can be issued as soon as the previous
//! layer's graph is built. MLX then reads it on its own stream while earlier
//! layers compute, and the layer multiplies the complete page with its route
//! remapped on-device — no host route copy at all.
//!
//! At most one prefetched layer is in flight. Its bytes are charged to the
//! prefill plan as a second complete-layer stream slot, so the prefetch never
//! spends memory the expert budget handed to retained layers.
//!
//! Layers whose page would need a transient decode (jangtq2 codebook layers in
//! any multi-token chunk) are excluded from layer geometry before a page is
//! planned. Planning one and dropping it afterwards did no storage read, but it
//! still ran memory admission (often draining the pipeline to clear the
//! MLX buffer cache) and booked a phantom full-layer source plan per streamed
//! layer per chunk, which made every codebook layer look streamed twice.

use mlx_bridge::MlxArray;

use crate::qwen3_5_text::expert_streaming::expert_pager::{
    Qwen3_5ExpertPager, Qwen3_5ExpertStreamingRequestShape, Qwen3_5PagedExpertWeights,
    codebook_page_multiplies_without_transient_decode,
};
use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::expert_reuse::ExpertPageDisposition;
use crate::qwen3_5_text::model::routed_layer_input::RoutedLayerInput;
use crate::{
    PerformanceAttribution, PerformanceCounter, should_commit_multi_token_union_as_complete_layer,
};
use engine_core::expert_paging::{QuantizedExpertLayerPlan, QuantizedExpertPageManifest};
use text_generation::execution_error::TextExecutionError;

/// Expected-coverage factor for "this chunk routes every expert".
///
/// A chunk of `T` tokens choosing `k` of `N` experts leaves an expert unrouted
/// with probability `(1 - k/N)^T ≈ e^(-T·k/N)`. At `T·k ≥ 8·N` the expected
/// count of unrouted experts is `N·e^-8`, under one expert for any layer of up
/// to 2,980 experts, so the routed union and the complete layer are the same
/// read and prefetching the complete layer wastes no storage bandwidth. That
/// bound assumes uniform routing; a skewed router leaves more experts unrouted,
/// so the read ahead may fetch a few experts the chunk never multiplies.
const COMPLETE_UNION_ASSIGNMENTS_PER_EXPERT: usize = 8;

/// Whether a `route_token_count`-token chunk is expected to route every expert.
#[must_use]
pub fn prefill_chunk_routes_complete_layer(
    route_token_count: i32,
    experts_per_token: usize,
    expert_capacity: usize,
) -> bool {
    let Ok(route_token_count) = usize::try_from(route_token_count) else {
        return false;
    };
    route_token_count > 1
        && expert_capacity > 0
        && route_token_count.saturating_mul(experts_per_token)
            >= expert_capacity.saturating_mul(COMPLETE_UNION_ASSIGNMENTS_PER_EXPERT)
}

/// Sound stream-slot bound for a sparse prompt that will not read complete
/// layers with read-ahead; `None` when the prompt's transient streamed plus
/// assembled pages reach the full two-layer prompt stream-slot reserve.
///
/// Partial-page assembly (`prefill_partial_page`) holds the streamed missing
/// experts, the gathered retained subset, and the concatenated assembled page
/// concurrently (~2× the routed union), so reserving only 1× under-reserves by
/// up to a full layer and pushes short prompts into MLX's 95% `mlx_buffer_cache`
/// collection line or memory-limit recovery.
pub(in crate::qwen3_5_text::model) fn sparse_short_prompt_stream_slot_bytes(
    prompt_token_count: u64,
    experts_per_token: usize,
    smallest_expert_capacity: usize,
    model_geometry: crate::ModelMemoryGeometry,
) -> Option<u64> {
    let prompt_tokens_i32 = i32::try_from(prompt_token_count).unwrap_or(i32::MAX);
    if prefill_chunk_routes_complete_layer(
        prompt_tokens_i32,
        experts_per_token,
        smallest_expert_capacity,
    ) {
        return None;
    }
    let routed_union_bytes = prompt_token_count
        .saturating_mul(model_geometry.largest_routed_expert_page_bytes)
        .min(model_geometry.largest_complete_expert_layer_bytes);
    let two_layer_slot_bytes = model_geometry
        .largest_complete_expert_layer_bytes
        .saturating_mul(2);
    let transient_assembly_bytes = routed_union_bytes.saturating_mul(2);
    (transient_assembly_bytes < two_layer_slot_bytes).then_some(transient_assembly_bytes)
}

/// Whether a layer's complete page could be multiplied as read, judged from
/// layer geometry alone so an unusable prefetch is never planned.
///
/// Mirrors `Qwen3_5PagedExpertWeights::multiplies_complete_page_without_transient_decode`:
/// affine and bfloat16 layers are always eligible for the read ahead, codebook
/// layers only under the shared codebook rule.
#[must_use]
pub fn layer_plan_allows_prefill_prefetch(
    layer_plan: &QuantizedExpertLayerPlan,
    route_token_count: i32,
    has_fused_codebook_decode_kernel: bool,
) -> bool {
    !layer_plan.stores_jangtq2_codebook_projection()
        || codebook_page_multiplies_without_transient_decode(
            route_token_count,
            has_fused_codebook_decode_kernel,
        )
}

/// The nearest later layer the prefetch should read, if any.
#[must_use]
pub fn next_prefill_prefetch_layer_index(
    completed_layer_index: usize,
    layer_count: usize,
    mut is_prefetch_candidate: impl FnMut(usize) -> bool,
) -> Option<usize> {
    (completed_layer_index.saturating_add(1)..layer_count)
        .find(|&layer_index| is_prefetch_candidate(layer_index))
}

/// Whether a layer the astro expert cache keeps part of may have its complete page read.
///
/// A chunk forward serves such a layer from its hot table and reads only
/// what the table lacks, so a complete read there would be wasted. A prompt
/// read one layer at a time reads the whole page once for all of its spans.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PartlyKeptLayers {
    Included,
    Excluded,
}

/// One complete layer whose lazy read MLX has already been asked to run.
#[derive(Debug)]
pub struct PrefetchedCompleteLayer {
    layer_index: usize,
    weights: Qwen3_5PagedExpertWeights,
    manifest: QuantizedExpertPageManifest,
}

impl PrefetchedCompleteLayer {
    pub(in crate::qwen3_5_text::model) const fn payload_byte_count(&self) -> u64 {
        self.manifest.payload_byte_count
    }
}

impl Qwen3_5Model {
    /// Tighter stream-slot reserve when a sparse prompt is too short to trigger
    /// complete-layer streaming and read-ahead.
    ///
    /// A short prompt streams only its routed union on one layer at a time with
    /// no read-ahead layer, so reserving two complete layers (e.g. 1.59 GB on a
    /// mixed 4/8-bit 35B-A3B) evicted warm `astro_expert_cache` tables for a
    /// second slot that could never be allocated.
    pub(in crate::qwen3_5_text::model) fn short_prompt_stream_slot_bytes(
        &self,
        prompt_token_count: u64,
        model_geometry: crate::ModelMemoryGeometry,
    ) -> Option<u64> {
        let expert_pager = self.expert_pager.as_ref()?;
        let smallest_expert_capacity = expert_pager
            .layer_plans()
            .iter()
            .map(|layer_plan| layer_plan.expert_capacity)
            .min()?;
        let experts_per_token = usize::try_from(self.config.experts_per_token()).unwrap_or(0);
        sparse_short_prompt_stream_slot_bytes(
            prompt_token_count,
            experts_per_token,
            smallest_expert_capacity,
            model_geometry,
        )
    }

    /// Whether a forward that routes `route_token_count` tokens reads this
    /// layer's complete page from storage: the tokens reach every expert,
    /// the page multiplies as read, the astro expert cache does not already keep the
    /// whole layer, and the residency plan is not giving the layer back.
    pub(in crate::qwen3_5_text::model) fn prompt_reads_complete_expert_layer(
        &self,
        expert_pager: &Qwen3_5ExpertPager,
        layer_index: usize,
        route_token_count: i32,
        partly_kept_layers: PartlyKeptLayers,
    ) -> bool {
        let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() else {
            return false;
        };
        let Some(layer_plan) = expert_pager.layer_plans().get(layer_index) else {
            return false;
        };
        let expert_capacity = layer_plan.expert_capacity;
        let experts_per_token = usize::try_from(self.config.experts_per_token()).unwrap_or(0);
        prefill_chunk_routes_complete_layer(route_token_count, experts_per_token, expert_capacity)
            && layer_plan_allows_prefill_prefetch(
                layer_plan,
                route_token_count,
                self.fused_jangtq2_gathered_projection_kernel.is_some(),
            )
            && matches!(
                self.expert_page_disposition(layer_index, expert_capacity),
                ExpertPageDisposition::Miss
            )
            && (partly_kept_layers == PartlyKeptLayers::Included
                || astro_expert_cache.borrow().occupied_slot_count(layer_index) == 0)
    }

    /// Drops a prefetched layer the current forward will not consume.
    pub fn discard_prefill_complete_layer_prefetch(&self) {
        self.prompt_expert_pages_in_hand
            .read_ahead_layer
            .borrow_mut()
            .take();
    }

    /// Drops a page read ahead for a layer before `layer_index`. A prompt
    /// read one layer at a time never goes back, so such a page can only
    /// occupy the slot and keep the next read from being issued.
    pub(in crate::qwen3_5_text::model) fn discard_read_ahead_before(&self, layer_index: usize) {
        let mut read_ahead_layer = self
            .prompt_expert_pages_in_hand
            .read_ahead_layer
            .borrow_mut();
        if read_ahead_layer
            .as_ref()
            .is_some_and(|read_ahead| read_ahead.layer_index < layer_index)
        {
            read_ahead_layer.take();
        }
    }

    /// Takes the prefetched complete page when it belongs to `layer_index`.
    pub(in crate::qwen3_5_text::model) fn take_prefetched_complete_layer(
        &self,
        layer_index: usize,
    ) -> Option<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest)> {
        let mut prefetch_slot = self
            .prompt_expert_pages_in_hand
            .read_ahead_layer
            .borrow_mut();
        if prefetch_slot
            .as_ref()
            .is_none_or(|prefetched| prefetched.layer_index != layer_index)
        {
            return None;
        }
        prefetch_slot
            .take()
            .map(|prefetched| (prefetched.weights, prefetched.manifest))
    }

    /// A chunk forward's read ahead: the next layer the astro expert cache keeps nothing
    /// of, since the chunk serves a partly kept layer from its hot table.
    pub(in crate::qwen3_5_text::model) fn read_next_chunk_layer_ahead(
        &self,
        completed_layer_index: usize,
        route_token_count: i32,
        performance_attribution: &mut PerformanceAttribution,
    ) {
        self.issue_prefill_complete_layer_prefetch(
            completed_layer_index,
            route_token_count,
            PartlyKeptLayers::Excluded,
            performance_attribution,
        );
    }

    /// Issues the next streamed layer's complete read after `completed_layer_index`.
    ///
    /// Failures are never fatal: the layer's ordinary mandatory read still
    /// runs when the prefetch is skipped, refused by memory admission, or
    /// unusable without a transient decode.
    pub(in crate::qwen3_5_text::model) fn issue_prefill_complete_layer_prefetch(
        &self,
        completed_layer_index: usize,
        route_token_count: i32,
        partly_kept_layers: PartlyKeptLayers,
        performance_attribution: &mut PerformanceAttribution,
    ) {
        if self
            .prompt_expert_pages_in_hand
            .read_ahead_layer
            .borrow()
            .is_some()
        {
            return;
        }
        let Some(expert_pager) = self.expert_pager.as_ref() else {
            return;
        };
        let Some(prefetch_layer_index) = self.next_layer_to_read_ahead(
            expert_pager,
            completed_layer_index,
            route_token_count,
            partly_kept_layers,
        ) else {
            return;
        };
        let has_fused_codebook_decode_kernel =
            self.fused_jangtq2_gathered_projection_kernel.is_some();
        let Some((weights, manifest)) = self.read_complete_layer_page_ahead(
            expert_pager,
            prefetch_layer_index,
            route_token_count,
            performance_attribution,
        ) else {
            return;
        };
        // The geometry filter above already excluded these pages; this guard
        // only keeps a future encoding from being multiplied with a decode the
        // stream slot does not reserve. A lazy page dropped here reads nothing.
        if !weights.multiplies_complete_page_without_transient_decode(
            route_token_count,
            has_fused_codebook_decode_kernel,
        ) {
            tracing::warn!(
                layer_index = prefetch_layer_index,
                "prefill prefetch planned a page that needs a transient decode"
            );
            return;
        }
        let mut page_arrays = Vec::new();
        weights.append_array_references(&mut page_arrays);
        if let Err(submission_error) = self.runtime.async_eval_arrays(&page_arrays) {
            tracing::debug!(
                layer_index = prefetch_layer_index,
                error = %submission_error,
                "skipped prefill complete-layer prefetch submission"
            );
            return;
        }
        performance_attribution.record_counter(
            PerformanceCounter::PrefillCompleteLayerPrefetchPayloadBytes,
            manifest.payload_byte_count,
        );
        *self
            .prompt_expert_pages_in_hand
            .read_ahead_layer
            .borrow_mut() = Some(PrefetchedCompleteLayer {
            layer_index: prefetch_layer_index,
            weights,
            manifest,
        });
    }

    /// The nearest layer after `completed_layer_index` whose complete page is
    /// worth reading ahead, if any.
    fn next_layer_to_read_ahead(
        &self,
        expert_pager: &Qwen3_5ExpertPager,
        completed_layer_index: usize,
        route_token_count: i32,
        partly_kept_layers: PartlyKeptLayers,
    ) -> Option<usize> {
        next_prefill_prefetch_layer_index(
            completed_layer_index,
            expert_pager.layer_plans().len(),
            |layer_index| {
                self.prompt_reads_complete_expert_layer(
                    expert_pager,
                    layer_index,
                    route_token_count,
                    partly_kept_layers,
                )
            },
        )
    }

    /// Streams the complete page of `prefetch_layer_index` from storage, or
    /// `None` when the read is refused or fails: the layer's ordinary
    /// mandatory read still runs then.
    fn read_complete_layer_page_ahead(
        &self,
        expert_pager: &Qwen3_5ExpertPager,
        prefetch_layer_index: usize,
        route_token_count: i32,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Option<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest)> {
        let expert_capacity = expert_pager.layer_plans()[prefetch_layer_index].expert_capacity;
        let complete_expert_ids: Vec<usize> = (0..expert_capacity).collect();
        match self.stream_complete_expert_page_reusing_astro_expert_cache(
            expert_pager,
            prefetch_layer_index,
            &complete_expert_ids,
            Qwen3_5ExpertStreamingRequestShape {
                route_token_count,
                routed_expert_count: expert_capacity,
            },
            performance_attribution,
        ) {
            Ok(complete_page) => Some(complete_page),
            Err(prefetch_error) => {
                tracing::debug!(
                    layer_index = prefetch_layer_index,
                    error = %prefetch_error,
                    "skipped prefill complete-layer prefetch"
                );
                None
            }
        }
    }

    /// Serves a multi-token chunk from a prefetched complete layer when one
    /// is staged for this layer. `Ok(None)` falls through to the retained
    /// and routed dispatch paths.
    pub(in crate::qwen3_5_text::model) fn dispatch_prefetched_complete_layer(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        if let Some((prefetched_weights, prefetched_manifest)) =
            self.take_prefetched_complete_layer(routed_layer_input.layer_index)
        {
            return Ok(Some(self.forward_moe_with_prefetched_complete_layer(
                routed_layer_input,
                prefetched_weights,
                prefetched_manifest,
                performance_attribution,
            )?));
        }
        Ok(None)
    }

    /// Multiplies a prefetched complete page with the route remapped on-device.
    ///
    /// The complete read is the chunk's routed union, so the plan may seat it
    /// exactly as it would seat a full-coverage union; the route feeds demand
    /// learning after the forward's single completion evaluation.
    pub(in crate::qwen3_5_text::model) fn forward_moe_with_prefetched_complete_layer(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        prefetched_weights: Qwen3_5PagedExpertWeights,
        prefetched_manifest: QuantizedExpertPageManifest,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let RoutedLayerInput {
            expert_pager,
            layer_index,
            selected_indices,
            selected_scores,
            mixture_of_experts_weights,
            hidden_states,
            should_use_compiled_elementwise_graphs,
            ..
        } = *routed_layer_input;
        let route_token_count = routed_layer_input.token_count;
        let expert_capacity = expert_pager.layer_plan(layer_index)?.expert_capacity;
        let complete_expert_ids: Vec<usize> = (0..expert_capacity).collect();
        if let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() {
            astro_expert_cache
                .borrow_mut()
                .record_disk_load(expert_capacity, prefetched_manifest.source_manifests.len());
            if should_commit_multi_token_union_as_complete_layer(
                route_token_count,
                true,
                self.expert_layer_state(layer_index),
                expert_capacity,
                expert_capacity,
            ) && astro_expert_cache.borrow_mut().try_adopt_complete_layer(
                &self.runtime,
                layer_index,
                &complete_expert_ids,
                &prefetched_weights,
            )? {
                performance_attribution.record_counter(
                    PerformanceCounter::ExpertResidencyReadThroughSeatedCompletePayloadBytes,
                    prefetched_manifest.payload_byte_count,
                );
            }
        }
        self.defer_expert_demand(layer_index, expert_capacity, selected_indices);
        performance_attribution.record_counter(
            PerformanceCounter::RetainedRouteAssignmentMissCount,
            u64::try_from(selected_indices.element_count()).unwrap_or(u64::MAX),
        );
        self.forward_moe_paged_with_performance_attribution(
            hidden_states,
            mixture_of_experts_weights,
            &prefetched_weights,
            &prefetched_manifest,
            selected_indices,
            &complete_expert_ids,
            selected_scores,
            should_use_compiled_elementwise_graphs,
            performance_attribution,
        )
    }
}
