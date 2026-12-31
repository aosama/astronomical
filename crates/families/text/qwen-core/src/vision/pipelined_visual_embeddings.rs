//! Multi-image Apple Neural Engine vision <-> GPU prompt-prefill pipelining
//! (issue #3689).
//!
//! When a multimodal request carries `>= 2` uncached images (or cached leading
//! images followed by an uncached image) and the loaded vision tower supports
//! asynchronous background execution (`QwenNeuralEngineVisionTower`), this
//! state machine resolves the first ready span immediately, dispatches the
//! next uncached image onto the background ANE vision worker, and returns
//! control to GPU prompt prefill. As GPU prefill reaches each missing image's
//! prompt token frontier, [`PipelinedVisualPrefillState::advance_to_next_frontier`]
//! joins the background image, persists it to `astro_ssd_prompt_cache`,
//! dispatches the next missing image immediately, and hands back the next
//! span's visual embeddings.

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

/// Outcome of preparing visual embeddings at generation start: either every
/// visual row is resolved upfront (`pipelined_visual_prefill == None`) or
/// Span 0's visual rows are ready while later images encode in the background.
pub struct PreparedSessionVisualEmbeddings {
    pub initial_visual_embeddings: Option<MlxArray>,
    pub pipelined_visual_prefill: Option<PipelinedVisualPrefillState>,
}

/// Request-scoped coordinator overlapping background ANE vision encoding of
/// Image `k + 1` with GPU prompt prefill of Span `k` (#3689).
pub struct PipelinedVisualPrefillState {
    request_id: RequestId,
    required_images: Vec<Qwen3_5VisualEmbeddingRequiredImage>,
    token_spans: Vec<Qwen3_5VisualEmbeddingTokenSpan>,
    processed_visual_images: Vec<ProcessedImage>,
    visual_embeddings_by_required_image: Vec<Option<MlxArray>>,
    missing_required_image_indexes: Vec<usize>,
    in_flight_missing_ordinal: usize,
    next_span_required_image_start: usize,
    ready_token_frontier: usize,
    visual_embedding_hidden_size: usize,
    in_flight_encode: Option<Box<dyn PendingSingleImageEncode>>,
    progress_reporter: LoadProgressReporter,
}

impl PipelinedVisualPrefillState {
    /// Exclusive prompt token offset up to which GPU prefill may advance
    /// before joining the in-flight background vision encode.
    #[must_use]
    pub const fn ready_token_frontier(&self) -> usize {
        self.ready_token_frontier
    }

    /// Joins the currently in-flight background vision encode, persists it to
    /// `astro_ssd_prompt_cache`, dispatches the following missing image if any
    /// remain, and returns `(next_span_visual_embeddings, has_more_frontiers)`.
    pub fn advance_to_next_frontier(
        &mut self,
        visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(Option<MlxArray>, bool), InferenceEngineError> {
        let pending_encode = self.in_flight_encode.take().ok_or_else(|| {
            visual_embedding_fatal_error("pipelined visual prefill has no in-flight vision encode")
        })?;
        let completed_required_index =
            self.missing_required_image_indexes[self.in_flight_missing_ordinal];
        let runtime = visual_embedding_context.runtime;
        let completed_embeddings = performance_attribution
            .measure_operation(
                PerformanceOperation::VisionEmbeddingEvaluationSynchronizationWait,
                |_performance_attribution| {
                    let embeddings =
                        pending_encode.finish(runtime, Some(&self.progress_reporter))?;
                    runtime.evaluate_arrays(&[&embeddings])?;
                    Ok::<_, text_generation::execution_error::TextExecutionError>(embeddings)
                },
            )
            .map_err(visual_embedding_runtime_error)?;

        let next_missing_ordinal = self.in_flight_missing_ordinal + 1;
        let has_more_frontiers = next_missing_ordinal < self.missing_required_image_indexes.len();
        if has_more_frontiers {
            // Dispatch the following missing image immediately so its ANE work
            // overlaps both SSD cache publication and MLX span concatenation.
            self.submit_missing_image_background(
                visual_embedding_context,
                next_missing_ordinal,
                performance_attribution,
            )?;
            self.in_flight_missing_ordinal = next_missing_ordinal;
            let next_required_index = self.missing_required_image_indexes[next_missing_ordinal];
            self.ready_token_frontier =
                self.token_spans[next_required_index].first_pad_token_offset();
        }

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

        let total_missing_images =
            u32::try_from(self.missing_required_image_indexes.len()).unwrap_or(u32::MAX);
        let completed_images = u32::try_from(next_missing_ordinal).unwrap_or(u32::MAX);
        self.progress_reporter.report_prompt_preparation(
            PromptPreparationStage::EncodingImages,
            completed_images,
            total_missing_images,
        );

        let span_required_end = if has_more_frontiers {
            self.missing_required_image_indexes[next_missing_ordinal]
        } else {
            self.required_images.len()
        };
        let span_arrays = assemble_suffix_visual_embeddings(
            runtime,
            &self.required_images,
            self.next_span_required_image_start..span_required_end,
            &mut self.visual_embeddings_by_required_image,
            self.visual_embedding_hidden_size,
        )?;
        self.next_span_required_image_start = span_required_end;
        let span_visual_embeddings =
            concatenate_and_reclaim_visual_embeddings(runtime, span_arrays)?;
        Ok((span_visual_embeddings, has_more_frontiers))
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
        let pending = performance_attribution
            .measure_operation(
                PerformanceOperation::VisionEmbeddingGraphConstruction,
                |_performance_attribution| {
                    vision_model.submit_single_image_background(
                        processed_image,
                        Some(&self.progress_reporter),
                    )
                },
            )
            .map_err(visual_embedding_runtime_error)?;
        self.in_flight_encode = Some(pending);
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
/// ready span (`>= 2` uncached images, or cached leading image(s) followed by
/// an uncached image). Falls back seamlessly to the direct upfront path for
/// single-image or GPU-vision requests.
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
    let can_overlap_spans = collected.missing_required_image_indexes.len() >= 2
        || (collected.missing_required_image_indexes.len() == 1
            && collected.missing_required_image_indexes[0] > 0);

    let Some(placement) = placement.filter(|_| supports_async_background && can_overlap_spans)
    else {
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
        return Ok(PreparedSessionVisualEmbeddings {
            initial_visual_embeddings,
            pipelined_visual_prefill: None,
        });
    };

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

    record_astro_ssd_prompt_cache_visual_counters(
        astro_ssd_prompt_cache_counters,
        &collected.hit_row_counts,
        collected.miss_count,
    );

    initialize_pipelined_visual_prefill(
        &visual_embedding_context,
        request_id,
        processed_visual_images,
        required_images,
        token_spans,
        collected,
        performance_attribution,
        progress_reporter,
    )
}

#[allow(clippy::too_many_arguments)]
fn initialize_pipelined_visual_prefill(
    visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
    request_id: RequestId,
    processed_visual_images: &[ProcessedImage],
    required_images: &[Qwen3_5VisualEmbeddingRequiredImage],
    token_spans: Vec<Qwen3_5VisualEmbeddingTokenSpan>,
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

    let (span_zero_required_end, first_in_flight_missing_ordinal) =
        if missing_required_image_indexes[0] > 0 {
            (missing_required_image_indexes[0], 0_usize)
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
            (missing_required_image_indexes[1], 1_usize)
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

    let first_in_flight_required_index =
        missing_required_image_indexes[first_in_flight_missing_ordinal];
    let ready_token_frontier = token_spans[first_in_flight_required_index].first_pad_token_offset();

    let mut pipeline_state = PipelinedVisualPrefillState {
        request_id,
        required_images: required_images.to_vec(),
        token_spans,
        processed_visual_images: processed_visual_images.to_vec(),
        visual_embeddings_by_required_image,
        missing_required_image_indexes,
        in_flight_missing_ordinal: first_in_flight_missing_ordinal,
        next_span_required_image_start: span_zero_required_end,
        ready_token_frontier,
        visual_embedding_hidden_size,
        in_flight_encode: None,
        progress_reporter: progress_reporter.clone(),
    };
    pipeline_state.submit_missing_image_background(
        visual_embedding_context,
        first_in_flight_missing_ordinal,
        performance_attribution,
    )?;

    Ok(PreparedSessionVisualEmbeddings {
        initial_visual_embeddings,
        pipelined_visual_prefill: Some(pipeline_state),
    })
}

#[cfg(test)]
#[path = "pipelined_visual_embeddings_tests.rs"]
mod tests;
