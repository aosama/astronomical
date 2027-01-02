//! Chunked prompt reading for [`HybridTextInferenceExecution`]:
//! - Policy-sized prompt stretches aligned to `astro_ssd_prompt_cache` blocks
//! - Multimodal `<|image_pad|>` embedding splicing
//! - Non-final stretch output-head vocabulary skipping (`prefill_chunk_state_only`)
//! - Final-stretch first-token sampling under the request's `TextSamplingStrategy`
//! - DFlash2 prompt-tail hidden-state tap capture (`4,096..8,192` token horizon)
//! - Background `astro_ssd_prompt_cache` block publication and `mlx_buffer_cache` reclaim

use std::time::Instant;

use engine_core::inference_engine::{GeneratedToken, InferenceEngineError};
use ipc_protocol::RequestId;

use super::backend::HybridServingBackend;
use super::engine::{HybridEngineRequest, HybridTextInferenceExecution};
use crate::astro_ssd_prompt_cache_capture::record_astro_ssd_prompt_cache_boundary_checkpoint;
use crate::generation_loop::prompt_reading_steps::{self, PromptStretch, PromptStretchTiming};
use crate::layers::hybrid_model::{HybridTapCaptureSpec, forward_hybrid_serving_stretch};
use crate::model::TextServingModel;
use crate::model::text_model::TextModel;
use crate::speculative::speculative_decode_driver;

const STREAMED_DRAFT_TAP_ROW_LIMIT: i32 = 4_096;
pub(super) const MAX_MULTI_STRETCH_PROMPT_TAP_ROWS: i32 = STREAMED_DRAFT_TAP_ROW_LIMIT * 2;

impl<B: HybridServingBackend> HybridTextInferenceExecution<B> {
    pub(super) fn advance_prompt_prefill_if_pending(
        &mut self,
        request_id: RequestId,
        active_request: &mut HybridEngineRequest,
    ) -> Result<Option<GeneratedToken>, InferenceEngineError> {
        let total_tokens = active_request.input_token_ids.len();
        let span = prompt_reading_steps::resolve_next_prefill_chunk_span(
            self,
            active_request,
            total_tokens,
        );
        let Some(span) = span else {
            return Ok(None);
        };
        let stretch = PromptStretch {
            prefill_start: span.prefill_start,
            prefill_end: span.prefill_start + span.attempted_prefill_chunk_token_count,
        };
        let t0 = Instant::now();
        let checkpoints = self.execute_prompt_stretch(active_request, stretch, total_tokens)?;
        let timing = PromptStretchTiming {
            forward_chunk_started_at: t0,
            forward_chunk_elapsed_millis: u64::try_from(t0.elapsed().as_millis())
                .unwrap_or(u64::MAX),
        };
        prompt_reading_steps::publish_and_advance_durable_prefill_state(
            self,
            active_request,
            stretch,
            checkpoints,
        )?;
        prompt_reading_steps::reclaim_mlx_buffer_cache_after_prefill_chunk(
            self,
            request_id,
            active_request,
            stretch,
        )?;
        prompt_reading_steps::prefill_progress_token(
            self,
            active_request,
            request_id,
            stretch,
            timing,
            None,
        )
        .map(Some)
    }

    fn execute_prompt_stretch(
        &self,
        active_request: &mut HybridEngineRequest,
        read_stretch: PromptStretch,
        prompt_token_count: usize,
    ) -> Result<Vec<crate::AstroSsdPromptCacheBoundaryCheckpoint>, InferenceEngineError> {
        let loaded = self.core.loaded_model()?;
        let (boundary_plan, ends_on_block_boundary) =
            self.plan_stretch_boundary_checkpoints(active_request, read_stretch);
        let tap_plan = speculative_decode_driver::prepare_prompt_stretch_tap_capture(
            loaded,
            active_request,
            read_stretch.prefill_start,
            read_stretch.token_count(),
            active_request.input_token_ids.len(),
            MAX_MULTI_STRETCH_PROMPT_TAP_ROWS,
        );
        let tap_spec = tap_plan
            .as_ref()
            .map(|(tap_ids, start_offset)| HybridTapCaptureSpec {
                tap_layer_ids: tap_ids,
                keep_from_token_offset: *start_offset,
            });
        let stretch_token_ids = active_request.input_token_ids
            [read_stretch.prefill_start..read_stretch.prefill_end]
            .to_vec();
        let initial_hidden =
            loaded.embed_stretch_with_optional_visuals(active_request, &stretch_token_ids)?;
        let is_final_stretch = read_stretch.prefill_end >= prompt_token_count;
        let mut outcome = forward_hybrid_serving_stretch(
            &loaded.model,
            initial_hidden,
            stretch_token_ids.len(),
            active_request.next_position_tokens,
            &mut active_request.request_decoder_state,
            boundary_plan,
            tap_spec,
            is_final_stretch,
            &mut active_request.performance_attribution,
        )?;
        if ends_on_block_boundary {
            let stretch_tokens = read_stretch.token_count();
            record_astro_ssd_prompt_cache_boundary_checkpoint(
                loaded.runtime(),
                active_request,
                stretch_tokens,
                &[stretch_tokens],
                &mut outcome.boundary_checkpoints,
            )?;
        }
        if tap_spec.is_some() {
            speculative_decode_driver::append_prompt_stretch_taps(
                loaded,
                active_request,
                &outcome.captured_layer_taps,
                outcome.first_tap_position,
                MAX_MULTI_STRETCH_PROMPT_TAP_ROWS,
            );
        }
        if is_final_stretch {
            let final_logits = outcome.final_logits.ok_or_else(|| {
                crate::engine_errors::fatal_engine_error(
                    "final prompt stretch produced no vocabulary logits",
                )
            })?;
            let first_reply_token = active_request.build_generated_token(loaded, &final_logits)?;
            loaded
                .async_evaluate_generation(
                    &first_reply_token,
                    &active_request.request_decoder_state,
                )
                .map_err(InferenceEngineError::from)?;
            active_request.set_pending_generated_token(first_reply_token);
        }
        Ok(outcome.boundary_checkpoints)
    }

    fn plan_stretch_boundary_checkpoints(
        &self,
        active_request: &HybridEngineRequest,
        stretch: PromptStretch,
    ) -> (Option<(Vec<usize>, usize)>, bool) {
        if !active_request.can_use_astro_ssd_prompt_cache {
            return (None, false);
        }
        let Some(store) = self.core.astro_ssd_prompt_cache.as_ref() else {
            return (None, false);
        };
        let block_tokens = store.model_contract_ref().block_token_count();
        split_interior_and_terminal_block_boundaries(stretch, block_tokens)
    }
}

/// Separates strictly interior block boundaries (`0 < offset < stretch.token_count()`,
/// collected mid-forward by `AstroSsdPromptCacheBoundaryCheckpointCollector`) from
/// a terminal block boundary (`stretch.prefill_end % block_tokens == 0`, captured
/// directly from `request_decoder_state` after the stretch finishes).
pub(super) fn split_interior_and_terminal_block_boundaries(
    stretch: PromptStretch,
    block_tokens: usize,
) -> (Option<(Vec<usize>, usize)>, bool) {
    if block_tokens == 0 || stretch.prefill_end <= stretch.prefill_start {
        return (None, false);
    }
    let mut interior_boundaries = Vec::new();
    let mut block_end = ((stretch.prefill_start / block_tokens) + 1) * block_tokens;
    while block_end < stretch.prefill_end {
        interior_boundaries.push(block_end - stretch.prefill_start);
        block_end += block_tokens;
    }
    let ends_on_block_boundary = stretch.prefill_end.is_multiple_of(block_tokens);
    let plan = (!interior_boundaries.is_empty()).then_some((interior_boundaries, block_tokens));
    (plan, ends_on_block_boundary)
}
