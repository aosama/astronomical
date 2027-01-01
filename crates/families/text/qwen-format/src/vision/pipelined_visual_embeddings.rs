//! Multi-image Apple Neural Engine vision <-> GPU prompt-prefill pipelining
//! with continuous background lookahead queueing and ready-frontier coalescing
//! (issues #3689, #3792).
//!
//! When a multimodal request carries multiple uncached images (or leading
//! cached/text tokens before an uncached image) and the loaded vision tower
//! supports asynchronous background execution (`QwenNeuralEngineVisionTower`),
//! this state machine keeps up to [`MAX_PIPELINED_VISION_LOOKAHEAD`] upcoming
//! images queued on `"ane-vision-encoder"` while MLX GPU prefills earlier
//! prompt tokens. At each frontier, [`PipelinedVisualPrefillState::advance_to_next_frontier`]
//! harvests the frontier image plus any consecutive already-finished images in
//! one coalesced span so GPU prefill runs full `4,096`-token chunks instead of
//! stalling on single-image micro-spans.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use engine_core::astro_ssd_prompt_cache::AstroSsdPromptCacheCounters;
use engine_core::inference_engine::LoadProgressReporter;
use ipc_protocol::{PromptPreparationStage, RequestId};
use mlx_bridge::MlxArray;
use text_generation::engine_errors::invalid_request_error;

use super::ProcessedImage;
use super::vision_encoder::{PendingSingleImageEncode, Qwen3_5VisionEncoder};
use super::visual_embeddings::{
    Qwen3_5VisualEmbeddingRequiredImage, Qwen3_5VisualEmbeddingSuffixPlan,
    Qwen3_5VisualEmbeddingTokenSpan, plan_qwen3_5_visual_embedding_token_spans,
};
use super::visual_embeddings_runtime::{
    CollectedVisualEmbeddingCacheState, VisualEmbeddingEngineContext,
    assemble_suffix_visual_embeddings, collect_visual_embedding_cache_state,
    concatenate_and_reclaim_visual_embeddings, encode_validate_and_publish_single_image,
    record_astro_ssd_prompt_cache_visual_counters, resolve_collected_visual_embeddings_upfront,
    validate_and_publish_single_missing_visual_embedding, visual_embedding_fatal_error,
    visual_embedding_runtime_error,
};
use crate::{InferenceEngineError, PerformanceAttribution, PerformanceOperation};

/// Maximum number of upcoming uncached images kept queued on the background ANE
/// vision worker at once (~16 s of continuous ANE lookahead with `< 32 MiB` of
/// buffered FP16 embeddings) (#3792).
pub const MAX_PIPELINED_VISION_LOOKAHEAD: usize = 8;

/// Minimum leading text tokens before the first uncached `<|image_pad|>` token
/// required to overlap even the very first image (`missing_ordinal == 0`) on
/// the background ANE worker while GPU immediately prefills the leading text
/// span at `t = 0 ms` (#3792).
pub const MIN_LEADING_TEXT_TOKENS_FOR_ASYNC_FIRST_IMAGE: usize = 512;

/// Sets the shared cooperative cancellation flag BEFORE `queued_encodes` drops
/// so early request cancellation or error skips not-yet-started queued images
/// in `0 ms` instead of waiting for every lookahead image to run `predict()`.
struct CancelVisionQueueOnDrop {
    cancel_token: Arc<AtomicBool>,
}

impl Drop for CancelVisionQueueOnDrop {
    fn drop(&mut self) {
        self.cancel_token.store(true, Ordering::Release);
    }
}

/// Outcome of preparing visual embeddings at generation start: either every
/// visual row is resolved upfront (`pipelined_visual_prefill == None`) or
/// Span 0's visual rows are ready while later images encode in the background.
pub struct PreparedSessionVisualEmbeddings {
    pub initial_visual_embeddings: Option<MlxArray>,
    pub pipelined_visual_prefill: Option<PipelinedVisualPrefillState>,
}

/// Request-scoped coordinator overlapping continuous background ANE vision
/// lookahead with GPU prompt prefill (#3689, #3792).
///
/// Field declaration order is a safety invariant: `cancel_on_drop` MUST precede
/// `queued_encodes` so Rust sets `cancel_token = true` before draining the
/// pending handles on early drop.
pub struct PipelinedVisualPrefillState {
    cancel_on_drop: CancelVisionQueueOnDrop,
    queued_encodes: VecDeque<(usize, Box<dyn PendingSingleImageEncode>)>,
    request_id: RequestId,
    required_images: Vec<Qwen3_5VisualEmbeddingRequiredImage>,
    token_spans: Vec<Qwen3_5VisualEmbeddingTokenSpan>,
    processed_visual_images: Vec<ProcessedImage>,
    visual_embeddings_by_required_image: Vec<Option<MlxArray>>,
    missing_required_image_indexes: Vec<usize>,
    next_missing_ordinal_to_queue: usize,
    completed_missing_count: usize,
    next_span_required_image_start: usize,
    ready_token_frontier: usize,
    visual_embedding_hidden_size: usize,
    progress_reporter: LoadProgressReporter,
}

impl PipelinedVisualPrefillState {
    /// Exclusive prompt token offset up to which GPU prefill may advance
    /// before joining the next unready background vision encode.
    #[must_use]
    pub const fn ready_token_frontier(&self) -> usize {
        self.ready_token_frontier
    }

    /// Number of background vision encodes currently queued ahead.
    #[must_use]
    pub fn queued_encode_count(&self) -> usize {
        self.queued_encodes.len()
    }

    /// Joins the frontier background vision encode plus any consecutive
    /// already-completed lookahead images, persists each to
    /// `astro_ssd_prompt_cache`, refills the lookahead queue, and returns
    /// `(coalesced_span_visual_embeddings, has_more_frontiers)`.
    pub fn advance_to_next_frontier(
        &mut self,
        visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(Option<MlxArray>, bool), InferenceEngineError> {
        let (first_missing_ordinal, first_pending_encode) =
            self.queued_encodes.pop_front().ok_or_else(|| {
                visual_embedding_fatal_error(
                    "pipelined visual prefill has no queued in-flight vision encode",
                )
            })?;
        self.finish_and_publish_queued_image(
            visual_embedding_context,
            first_missing_ordinal,
            first_pending_encode,
            performance_attribution,
        )?;

        // Coalesce every additional consecutive image that already finished in
        // the background so GPU prefill can sweep across multiple images in
        // full 4,096-token chunks instead of micro-spans (#3792).
        while self
            .queued_encodes
            .front()
            .is_some_and(|(_, pending)| pending.is_ready())
        {
            let (ready_ordinal, ready_pending) = self
                .queued_encodes
                .pop_front()
                .expect("checked non-empty ready front above");
            self.finish_and_publish_queued_image(
                visual_embedding_context,
                ready_ordinal,
                ready_pending,
                performance_attribution,
            )?;
        }

        // Refill the sliding lookahead window immediately so `"ane-vision-encoder"`
        // stays continuously saturated while GPU prefills the coalesced span.
        self.fill_lookahead_queue(visual_embedding_context, performance_attribution)?;

        let next_unready_ordinal = self
            .queued_encodes
            .front()
            .map(|&(ordinal, _)| ordinal)
            .or_else(|| {
                (self.next_missing_ordinal_to_queue < self.missing_required_image_indexes.len())
                    .then_some(self.next_missing_ordinal_to_queue)
            });

        let (span_required_end, has_more_frontiers) =
            if let Some(unready_ordinal) = next_unready_ordinal {
                let unready_required_index = self.missing_required_image_indexes[unready_ordinal];
                self.ready_token_frontier =
                    self.token_spans[unready_required_index].first_pad_token_offset();
                (unready_required_index, true)
            } else {
                (self.required_images.len(), false)
            };

        let span_arrays = assemble_suffix_visual_embeddings(
            visual_embedding_context.runtime,
            &self.required_images,
            self.next_span_required_image_start..span_required_end,
            &mut self.visual_embeddings_by_required_image,
            self.visual_embedding_hidden_size,
        )?;
        self.next_span_required_image_start = span_required_end;
        let span_visual_embeddings = concatenate_and_reclaim_visual_embeddings(
            visual_embedding_context.runtime,
            span_arrays,
        )?;
        Ok((span_visual_embeddings, has_more_frontiers))
    }

    fn finish_and_publish_queued_image(
        &mut self,
        visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
        missing_ordinal: usize,
        pending_encode: Box<dyn PendingSingleImageEncode>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), InferenceEngineError> {
        let completed_required_index = self.missing_required_image_indexes[missing_ordinal];
        let runtime = visual_embedding_context.runtime;
        let progress_reporter = self.progress_reporter.clone();
        let completed_embeddings = performance_attribution
            .measure_operation(
                PerformanceOperation::VisionEmbeddingEvaluationSynchronizationWait,
                |_performance_attribution| {
                    let embeddings = pending_encode.finish(runtime, Some(&progress_reporter))?;
                    runtime.evaluate_arrays(&[&embeddings])?;
                    Ok::<_, text_generation::execution_error::TextExecutionError>(embeddings)
                },
            )
            .map_err(visual_embedding_runtime_error)?;

        let completed_required_image = &self.required_images[completed_required_index];
        validate_and_publish_single_missing_visual_embedding(
            visual_embedding_context,
            &self.processed_visual_images,
            completed_required_image,
            &completed_embeddings,
            self.visual_embedding_hidden_size,
            self.request_id,
        )?;
        self.visual_embeddings_by_required_image[completed_required_index] =
            Some(completed_embeddings);

        self.completed_missing_count = self.completed_missing_count.saturating_add(1);
        let total_missing_images =
            u32::try_from(self.missing_required_image_indexes.len()).unwrap_or(u32::MAX);
        let completed_images = u32::try_from(self.completed_missing_count).unwrap_or(u32::MAX);
        self.progress_reporter.report_prompt_preparation(
            PromptPreparationStage::EncodingImages,
            completed_images,
            total_missing_images,
        );
        Ok(())
    }

    fn fill_lookahead_queue(
        &mut self,
        visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), InferenceEngineError> {
        while self.queued_encodes.len() < MAX_PIPELINED_VISION_LOOKAHEAD
            && self.next_missing_ordinal_to_queue < self.missing_required_image_indexes.len()
        {
            let missing_ordinal = self.next_missing_ordinal_to_queue;
            self.submit_missing_image_background(
                visual_embedding_context,
                missing_ordinal,
                performance_attribution,
            )?;
            self.next_missing_ordinal_to_queue = missing_ordinal + 1;
        }
        Ok(())
    }

    fn submit_missing_image_background(
        &mut self,
        visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
        missing_ordinal: usize,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), InferenceEngineError> {
        let vision_model = visual_embedding_context.vision_model.ok_or_else(|| {
            visual_embedding_fatal_error("Qwen3.5 image request lost the loaded vision model")
        })?;
        let required_index = self.missing_required_image_indexes[missing_ordinal];
        let image_index = self.required_images[required_index].image_index();
        let processed_image = self
            .processed_visual_images
            .get(image_index)
            .ok_or_else(|| {
                visual_embedding_fatal_error("pipelined visual prefill refers to a missing image")
            })?;
        let cancel_token = Arc::clone(&self.cancel_on_drop.cancel_token);
        let progress_reporter = self.progress_reporter.clone();
        let pending = performance_attribution
            .measure_operation(
                PerformanceOperation::VisionEmbeddingGraphConstruction,
                |_performance_attribution| {
                    vision_model.submit_single_image_background_cancellable(
                        processed_image,
                        Some(&progress_reporter),
                        Some(cancel_token),
                    )
                },
            )
            .map_err(visual_embedding_runtime_error)?;
        self.queued_encodes.push_back((missing_ordinal, pending));
        Ok(())
    }
}

/// Prompt-slice inputs needed to anchor image boundaries for pipelined
/// multi-image prefill.
pub struct PipelinedVisualPlacement<'a> {
    pub prompt_token_ids: &'a [u32],
    pub prefill_cursor: usize,
    pub image_pad_token_id: u32,
}

/// Request-scoped inputs to [`prepare_pipelined_or_resolved_visual_embeddings`].
pub struct VisualEmbeddingResolutionInputs<'a> {
    pub request_id: RequestId,
    pub processed_visual_images: &'a [ProcessedImage],
    pub visual_embedding_suffix_plan: &'a Qwen3_5VisualEmbeddingSuffixPlan,
    pub placement: Option<PipelinedVisualPlacement<'a>>,
}

/// Resolves visual embeddings for a request, automatically enabling
/// ANE-vision <-> GPU-prefill pipelining when the vision tower supports
/// background execution and at least one uncached image can overlap an earlier
/// ready span (`>= 2` uncached images, cached leading image(s), or `>= 512`
/// leading text tokens before the first uncached image).
pub fn prepare_pipelined_or_resolved_visual_embeddings(
    visual_embedding_context: VisualEmbeddingEngineContext<'_>,
    astro_ssd_prompt_cache_counters: &mut AstroSsdPromptCacheCounters,
    inputs: VisualEmbeddingResolutionInputs<'_>,
    performance_attribution: &mut PerformanceAttribution,
    progress_reporter: &LoadProgressReporter,
) -> Result<PreparedSessionVisualEmbeddings, InferenceEngineError> {
    let VisualEmbeddingResolutionInputs {
        request_id,
        processed_visual_images,
        visual_embedding_suffix_plan,
        placement,
    } = inputs;
    if visual_embedding_suffix_plan.remaining_visual_embedding_row_count() == 0 {
        return Ok(PreparedSessionVisualEmbeddings {
            initial_visual_embeddings: None,
            pipelined_visual_prefill: None,
        });
    }
    let required_images = visual_embedding_suffix_plan.required_images();
    let collected = collect_visual_embedding_cache_state(
        &visual_embedding_context,
        required_images,
        processed_visual_images,
        request_id,
    )?;

    let supports_async_background = visual_embedding_context
        .vision_model
        .is_some_and(Qwen3_5VisionEncoder::supports_async_background_encode);

    if supports_async_background
        && !collected.missing_required_image_indexes.is_empty()
        && let Some(placement) = placement
    {
        let token_spans = plan_qwen3_5_visual_embedding_token_spans(
            placement.prompt_token_ids,
            placement.prefill_cursor,
            visual_embedding_suffix_plan,
            placement.image_pad_token_id,
        )
        .map_err(|plan_error| {
            invalid_request_error(format!(
                "visual embedding token span planning failed: {plan_error}"
            ))
        })?;
        let first_missing_required_index = collected.missing_required_image_indexes[0];
        let first_missing_pad_offset =
            token_spans[first_missing_required_index].first_pad_token_offset();
        let has_long_leading_text_span = first_missing_pad_offset
            .saturating_sub(placement.prefill_cursor)
            >= MIN_LEADING_TEXT_TOKENS_FOR_ASYNC_FIRST_IMAGE;
        let can_overlap_spans = collected.missing_required_image_indexes.len() >= 2
            || first_missing_required_index > 0
            || has_long_leading_text_span;

        if can_overlap_spans {
            record_astro_ssd_prompt_cache_visual_counters(
                astro_ssd_prompt_cache_counters,
                &collected.hit_row_counts,
                collected.miss_count,
            );
            return initialize_pipelined_visual_prefill(
                &visual_embedding_context,
                request_id,
                processed_visual_images,
                required_images,
                token_spans,
                has_long_leading_text_span,
                collected,
                performance_attribution,
                progress_reporter,
            );
        }
    }

    let initial_visual_embeddings = resolve_collected_visual_embeddings_upfront(
        &visual_embedding_context,
        astro_ssd_prompt_cache_counters,
        request_id,
        processed_visual_images,
        required_images,
        collected,
        performance_attribution,
        progress_reporter,
    )?;
    Ok(PreparedSessionVisualEmbeddings {
        initial_visual_embeddings,
        pipelined_visual_prefill: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn initialize_pipelined_visual_prefill(
    visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
    request_id: RequestId,
    processed_visual_images: &[ProcessedImage],
    required_images: &[Qwen3_5VisualEmbeddingRequiredImage],
    token_spans: Vec<Qwen3_5VisualEmbeddingTokenSpan>,
    has_long_leading_text_span: bool,
    collected: CollectedVisualEmbeddingCacheState,
    performance_attribution: &mut PerformanceAttribution,
    progress_reporter: &LoadProgressReporter,
) -> Result<PreparedSessionVisualEmbeddings, InferenceEngineError> {
    let CollectedVisualEmbeddingCacheState {
        visual_embedding_hidden_size,
        mut visual_embeddings_by_required_image,
        missing_required_image_indexes,
        missing_processed_visual_images,
        ..
    } = collected;
    let total_missing_images =
        u32::try_from(missing_required_image_indexes.len()).unwrap_or(u32::MAX);
    progress_reporter.report_prompt_preparation(
        PromptPreparationStage::EncodingImages,
        0,
        total_missing_images,
    );

    let (span_zero_required_end, first_queued_missing_ordinal, completed_missing_count) =
        if missing_required_image_indexes[0] > 0 || has_long_leading_text_span {
            // Span 0 (`prefill_cursor .. first_missing_pad_offset`) contains
            // only leading text and/or already-cached images, so GPU prefill
            // can start immediately at `t = 0 ms` while even Image #0 queues
            // onto the background ANE vision worker (#3792).
            (missing_required_image_indexes[0], 0_usize, 0_usize)
        } else {
            let first_required_index = missing_required_image_indexes[0];
            let first_embeddings = encode_validate_and_publish_single_image(
                visual_embedding_context,
                processed_visual_images,
                &required_images[first_required_index],
                &missing_processed_visual_images[0],
                visual_embedding_hidden_size,
                request_id,
                performance_attribution,
                progress_reporter,
            )?;
            visual_embeddings_by_required_image[first_required_index] = Some(first_embeddings);
            progress_reporter.report_prompt_preparation(
                PromptPreparationStage::EncodingImages,
                1,
                total_missing_images,
            );
            (missing_required_image_indexes[1], 1_usize, 1_usize)
        };

    let span_zero_arrays = assemble_suffix_visual_embeddings(
        visual_embedding_context.runtime,
        required_images,
        0..span_zero_required_end,
        &mut visual_embeddings_by_required_image,
        visual_embedding_hidden_size,
    )?;
    let initial_visual_embeddings = concatenate_and_reclaim_visual_embeddings(
        visual_embedding_context.runtime,
        span_zero_arrays,
    )?;

    let first_queued_required_index = missing_required_image_indexes[first_queued_missing_ordinal];
    let ready_token_frontier = token_spans[first_queued_required_index].first_pad_token_offset();

    let mut pipeline_state = PipelinedVisualPrefillState {
        cancel_on_drop: CancelVisionQueueOnDrop {
            cancel_token: Arc::new(AtomicBool::new(false)),
        },
        queued_encodes: VecDeque::with_capacity(MAX_PIPELINED_VISION_LOOKAHEAD),
        request_id,
        required_images: required_images.to_vec(),
        token_spans,
        processed_visual_images: processed_visual_images.to_vec(),
        visual_embeddings_by_required_image,
        missing_required_image_indexes,
        next_missing_ordinal_to_queue: first_queued_missing_ordinal,
        completed_missing_count,
        next_span_required_image_start: span_zero_required_end,
        ready_token_frontier,
        visual_embedding_hidden_size,
        progress_reporter: progress_reporter.clone(),
    };
    pipeline_state.fill_lookahead_queue(visual_embedding_context, performance_attribution)?;

    Ok(PreparedSessionVisualEmbeddings {
        initial_visual_embeddings,
        pipelined_visual_prefill: Some(pipeline_state),
    })
}

#[cfg(test)]
#[path = "pipelined_visual_embeddings_tests.rs"]
mod tests;
