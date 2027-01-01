//! One streamed expert layer, held for every span of a prompt that is read
//! one layer at a time.
//!
//! Chunk by chunk, an expert model reads a streamed layer once per chunk.
//! One layer at a time, the layer's complete page is read once and
//! multiplied by every span of the prompt before the next layer is read
//! (issue #2221). The page is the read-ahead of
//! `prefill_complete_layer_prefetch` when that read was this layer's, and a
//! fresh read otherwise.
//!
//! A complete page is the right read when the prompt is long enough to route
//! to every expert and the page multiplies as read
//! (`prompt_reads_complete_expert_layer`). Otherwise nothing is held and
//! each span reads the experts it routes to, as a chunk does.
//!
//! A layer the astro expert cache keeps only part of is held like any other: the whole
//! page is read once and its hot table is left alone unless the residency
//! plan lets the astro expert cache adopt the complete layer in its place.

use mlx_bridge::MlxArray;

use crate::qwen3_5_text::expert_streaming::expert_pager::{
    Qwen3_5ExpertPager, Qwen3_5ExpertStreamingRequestShape, Qwen3_5PagedExpertWeights,
};
use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::prefill_complete_layer_prefetch::PartlyKeptLayers;
use crate::qwen3_5_text::model::routed_layer_input::RoutedLayerInput;
use crate::qwen3_5_text::{
    PerformanceAttribution, PerformanceCounter, should_commit_multi_token_union_as_complete_layer,
};
use engine_core::expert_paging::QuantizedExpertPageManifest;
use text_generation::execution_error::TextExecutionError;

/// The complete page of the layer a layer-at-a-time prompt is working on.
#[derive(Debug)]
pub struct HeldPromptExpertLayer {
    layer_index: usize,
    weights: Qwen3_5PagedExpertWeights,
    manifest: QuantizedExpertPageManifest,
}

/// The complete expert pages a prompt forward has in hand: the layer it is
/// working on, and the layer read ahead while that one computes.
#[derive(Debug, Default)]
pub struct PromptExpertPagesInHand {
    pub(in crate::qwen3_5_text::model) held_layer:
        std::cell::RefCell<Option<HeldPromptExpertLayer>>,
    pub(in crate::qwen3_5_text::model) read_ahead_layer: std::cell::RefCell<
        Option<
            crate::qwen3_5_text::model::prefill_complete_layer_prefetch::PrefetchedCompleteLayer,
        >,
    >,
    /// Peak bytes of transient operation-local expert weight pages alive during
    /// any single span of the active prompt layer pass.
    pub(in crate::qwen3_5_text::model) peak_layer_operation_local_streamed_bytes:
        std::cell::Cell<u64>,
    /// Running sum of transient operation-local expert weight pages alive in
    /// the current span of the active prompt layer pass.
    pub(in crate::qwen3_5_text::model) current_span_operation_local_streamed_bytes:
        std::cell::Cell<u64>,
}

/// Bytes of the expert pages in hand during one prompt layer step.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ExpertPagesInHandBytes {
    /// The complete layer being worked on.
    pub held_bytes: u64,
    /// The complete layer read ahead, which outlives this layer's step.
    pub read_ahead_bytes: u64,
    /// Largest operation-local routed expert page streamed during this layer's
    /// spans and dropped before the layer completed.
    pub operation_local_streamed_bytes: u64,
}

impl Qwen3_5Model {
    /// Resets the per-layer peak of operation-local streamed expert pages
    /// before a new prompt layer pass begins.
    pub(in crate::qwen3_5_text::model) fn reset_layer_operation_local_streamed_bytes(&self) {
        self.prompt_expert_pages_in_hand
            .peak_layer_operation_local_streamed_bytes
            .set(0);
        self.prompt_expert_pages_in_hand
            .current_span_operation_local_streamed_bytes
            .set(0);
    }

    /// Resets the single-span transient weight-page sum before a new span starts
    /// so multi-span layers take the peak across spans rather than summing
    /// non-overlapping spans.
    pub(in crate::qwen3_5_text::model) fn begin_span_operation_local_streamed_bytes(&self) {
        self.prompt_expert_pages_in_hand
            .current_span_operation_local_streamed_bytes
            .set(0);
    }

    /// Records transient operation-local expert weight page bytes alive during
    /// this prompt layer pass so the layer-end memory step accounts for them as
    /// in-flight weights rather than MLX working buffers.
    pub(in crate::qwen3_5_text::model) fn note_operation_local_streamed_page_bytes(
        &self,
        payload_byte_count: u64,
    ) {
        let span_cell = &self
            .prompt_expert_pages_in_hand
            .current_span_operation_local_streamed_bytes;
        let updated_span_bytes = span_cell.get().saturating_add(payload_byte_count);
        span_cell.set(updated_span_bytes);
        let peak_cell = &self
            .prompt_expert_pages_in_hand
            .peak_layer_operation_local_streamed_bytes;
        if updated_span_bytes > peak_cell.get() {
            peak_cell.set(updated_span_bytes);
        }
    }

    /// What the pages in hand occupy, for the ledger's slots.
    pub(in crate::qwen3_5_text::model) fn expert_pages_in_hand_bytes(
        &self,
    ) -> ExpertPagesInHandBytes {
        ExpertPagesInHandBytes {
            held_bytes: self
                .prompt_expert_pages_in_hand
                .held_layer
                .borrow()
                .as_ref()
                .map_or(0, |held_layer| held_layer.manifest.payload_byte_count),
            read_ahead_bytes: self
                .prompt_expert_pages_in_hand
                .read_ahead_layer
                .borrow()
                .as_ref()
                .map_or(0, crate::qwen3_5_text::model::prefill_complete_layer_prefetch::PrefetchedCompleteLayer::payload_byte_count),
            operation_local_streamed_bytes: self
                .prompt_expert_pages_in_hand
                .peak_layer_operation_local_streamed_bytes
                .get(),
        }
    }

    /// Before a layer's spans: takes the layer's complete page in hand when
    /// the prompt reads it whole and the astro expert cache does not keep it.
    ///
    /// A read that fails is not fatal here. Nothing is held, and each span
    /// then reads its own experts and reports the failure if it persists.
    pub(in crate::qwen3_5_text::model) fn hold_prompt_expert_layer(
        &self,
        layer_index: usize,
        spans_token_count: i32,
        performance_attribution: &mut PerformanceAttribution,
    ) {
        self.release_held_prompt_expert_layer();
        self.discard_read_ahead_before(layer_index);
        let (Some(expert_pager), Some(astro_expert_cache)) =
            (self.expert_pager.as_ref(), self.astro_expert_cache.as_ref())
        else {
            return;
        };
        if !self.prompt_reads_complete_expert_layer(
            expert_pager,
            layer_index,
            spans_token_count,
            PartlyKeptLayers::Included,
        ) {
            return;
        }
        let Some((weights, manifest)) = self.complete_prompt_expert_layer_page(
            expert_pager,
            layer_index,
            spans_token_count,
            performance_attribution,
        ) else {
            return;
        };
        let expert_capacity = manifest.expert_ids.len();
        astro_expert_cache
            .borrow_mut()
            .record_disk_load(expert_capacity, manifest.source_manifests.len());
        if should_commit_multi_token_union_as_complete_layer(
            spans_token_count,
            true,
            self.expert_layer_state(layer_index),
            expert_capacity,
            expert_capacity,
        ) && self.adopt_held_layer_into_astro_expert_cache(
            astro_expert_cache,
            layer_index,
            &manifest,
            &weights,
        ) {
            crate::qwen3_5_text::model::expert_paging::expert_reuse::record_read_through_seated_payload(
                performance_attribution,
                true,
                manifest.payload_byte_count,
            );
        }
        *self.prompt_expert_pages_in_hand.held_layer.borrow_mut() = Some(HeldPromptExpertLayer {
            layer_index,
            weights,
            manifest,
        });
    }

    /// Offers the page to the astro expert cache, which shares its arrays when the layer
    /// fits. A runtime failure leaves the layer streamed for this prompt.
    fn adopt_held_layer_into_astro_expert_cache(
        &self,
        astro_expert_cache: &std::cell::RefCell<
            crate::qwen3_5_text::expert_streaming::AstroExpertCache,
        >,
        layer_index: usize,
        manifest: &QuantizedExpertPageManifest,
        weights: &Qwen3_5PagedExpertWeights,
    ) -> bool {
        match astro_expert_cache.borrow_mut().try_adopt_complete_layer(
            &self.runtime,
            layer_index,
            &manifest.expert_ids,
            weights,
        ) {
            Ok(was_adopted) => was_adopted,
            Err(adoption_error) => {
                tracing::warn!(
                    layer_index,
                    error = %adoption_error,
                    "the astro expert cache could not adopt a prompt layer's page; the layer streams for this prompt"
                );
                false
            }
        }
    }

    /// The layer's complete page: the read-ahead when it was this layer's,
    /// and a read from storage otherwise.
    fn complete_prompt_expert_layer_page(
        &self,
        expert_pager: &Qwen3_5ExpertPager,
        layer_index: usize,
        spans_token_count: i32,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Option<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest)> {
        if let Some(read_ahead_page) = self.take_prefetched_complete_layer(layer_index) {
            return Some(read_ahead_page);
        }
        let expert_capacity = expert_pager.layer_plan(layer_index).ok()?.expert_capacity;
        let complete_expert_ids: Vec<usize> = (0..expert_capacity).collect();
        match self.stream_complete_expert_page_reusing_astro_expert_cache(
            expert_pager,
            layer_index,
            &complete_expert_ids,
            Qwen3_5ExpertStreamingRequestShape {
                route_token_count: spans_token_count,
                routed_expert_count: expert_capacity,
            },
            performance_attribution,
        ) {
            Ok(complete_page) => Some(complete_page),
            Err(read_error) => {
                tracing::debug!(
                    layer_index,
                    error = %read_error,
                    "could not read a prompt layer's complete page ahead of its spans"
                );
                None
            }
        }
    }

    /// After a layer's last span, and whenever a prompt stops early: lets
    /// the held page go. The spans already built still reference its arrays,
    /// so the bytes free when the last of them has been computed.
    pub fn release_held_prompt_expert_layer(&self) {
        self.prompt_expert_pages_in_hand
            .held_layer
            .borrow_mut()
            .take();
    }

    /// Serves a multi-token forward from a complete page already in hand
    /// for this layer: the page a prompt read one layer at a time holds for
    /// all of its spans, or the page a chunk forward read ahead for this one
    /// use. `Ok(None)` falls through to the retained and routed dispatch
    /// paths.
    pub(in crate::qwen3_5_text::model) fn dispatch_complete_layer_page_in_hand(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        if let Some(handled) =
            self.dispatch_held_prompt_expert_layer(routed_layer_input, performance_attribution)?
        {
            return Ok(Some(handled));
        }
        self.dispatch_prefetched_complete_layer(routed_layer_input, performance_attribution)
    }

    /// Multiplies one span by the held page with its route remapped
    /// on-device, when the page in hand is this layer's. `Ok(None)` leaves
    /// the layer to the other dispatch paths.
    fn dispatch_held_prompt_expert_layer(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let layer_index = routed_layer_input.layer_index;
        let held_prompt_expert_layer = self.prompt_expert_pages_in_hand.held_layer.borrow();
        let Some(held_layer) = held_prompt_expert_layer
            .as_ref()
            .filter(|held_layer| held_layer.layer_index == layer_index)
        else {
            return Ok(None);
        };
        self.run_complete_expert_layer_page(
            layer_index,
            routed_layer_input,
            &held_layer.weights,
            &held_layer.manifest,
            &held_layer.manifest.expert_ids,
            performance_attribution,
        )
        .map(Some)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_text::model) fn run_complete_expert_layer_page(
        &self,
        layer_index: usize,
        routed_layer_input: &RoutedLayerInput<'_>,
        weights: &Qwen3_5PagedExpertWeights,
        manifest: &QuantizedExpertPageManifest,
        expert_ids: &[usize],
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let selected_indices = routed_layer_input.selected_indices;
        self.defer_expert_demand(layer_index, manifest.expert_ids.len(), selected_indices);
        performance_attribution.record_counter(
            PerformanceCounter::RetainedRouteAssignmentMissCount,
            u64::try_from(selected_indices.element_count()).unwrap_or(u64::MAX),
        );
        self.forward_moe_paged_with_performance_attribution(
            routed_layer_input,
            weights,
            manifest,
            expert_ids,
            performance_attribution,
        )
    }
}

impl Qwen3_5Model {
    /// After an expert layer's last span: waits for the layer and records
    /// its spans' routes as prompt demand.
    ///
    /// A route is a slice of the table the router ranks every expert in, a
    /// kilobyte per token on a 256-expert layer, and holding the slice holds
    /// the table. Left for the wait that ends the prompt, every layer's
    /// tables stayed alive together: measured on a 10,240-token prompt,
    /// memory rose 10 MB with each layer, 0.4 GB by the last. Recorded
    /// here, they free as each layer finishes.
    ///
    /// The wait is the one the next layer's first span would make anyway. A
    /// dense model has no routes and keeps building the next layer's graph
    /// while this one computes.
    pub(in crate::qwen3_5_text::model) fn record_finished_expert_layer_routes(
        &self,
        previous_layer_output: &mut Option<MlxArray>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        if self.astro_expert_cache.is_none() {
            return Ok(());
        }
        self.wait_for_previous_layer(previous_layer_output, performance_attribution)?;
        self.record_deferred_expert_demand(performance_attribution);
        Ok(())
    }

    /// Reads the next streamed expert layer ahead once the first span this
    /// pass over the layer runs is submitted.
    ///
    /// That submission waited for the previous layer, so its page is gone
    /// and at most two are alive: this layer's and the one read here while
    /// this layer computes. Reading any earlier would hold three.
    pub(in crate::qwen3_5_text::model) fn read_next_expert_layer_ahead_after_first_span(
        &self,
        submitted_span_index: usize,
        layer_index: usize,
        spans_token_count: i32,
        performance_attribution: &mut PerformanceAttribution,
    ) {
        if submitted_span_index != 0 {
            return;
        }
        self.issue_prefill_complete_layer_prefetch(
            layer_index,
            spans_token_count,
            PartlyKeptLayers::Included,
            performance_attribution,
        );
    }
}
