//! Reading the prompt, one chunk an engine step.

use std::time::Instant;

use engine_core::InferenceEngineError;
use engine_core::inference_engine::contract::GeneratedToken;
use ipc_protocol::RequestId;
use text_generation::AstroSsdPromptCacheBoundaryCheckpoint;
use text_generation::astro_ssd_prompt_cache_capture::record_astro_ssd_prompt_cache_boundary_checkpoint;
use text_generation::generation_loop::prompt_reading_steps::{
    self, PromptStretch, PromptStretchTiming,
};
use text_generation::model::TextServingModel;
use text_generation::model::text_model::TextModel;

use super::engine::{Inkling2EngineRequest, Inkling2InferenceExecution};

impl Inkling2InferenceExecution {
    /// Reads the next chunk of the prompt and reports it; `None` once the
    /// whole prompt is read. The last chunk also samples the first reply
    /// token, so the reply needs no forward of its own to begin.
    pub(super) fn advance_prompt_prefill_if_pending(
        &mut self,
        request_id: RequestId,
        active_request: &mut Inkling2EngineRequest,
    ) -> Result<Option<GeneratedToken>, InferenceEngineError> {
        let prompt_token_count = active_request.input_token_ids.len();
        let Some(chunk_span) = prompt_reading_steps::resolve_next_prefill_chunk_span(
            self,
            active_request,
            prompt_token_count,
        ) else {
            return Ok(None);
        };
        let read_stretch = PromptStretch {
            prefill_start: chunk_span.prefill_start,
            prefill_end: chunk_span.prefill_start + chunk_span.attempted_prefill_chunk_token_count,
        };
        let started_at = Instant::now();
        self.read_prompt_stretch(active_request, read_stretch, prompt_token_count)?;
        let elapsed_millis = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.settle_read_stretch(request_id, active_request, read_stretch)?;
        let stretch_timing = PromptStretchTiming {
            forward_chunk_started_at: started_at,
            forward_chunk_elapsed_millis: elapsed_millis,
        };
        prompt_reading_steps::prefill_progress_token(
            self,
            active_request,
            request_id,
            read_stretch,
            stretch_timing,
            None,
        )
        .map(Some)
    }

    /// Moves the request past a stretch it has read, saves the block the
    /// stretch completed in the `astro_ssd_prompt_cache`, and gives back
    /// what the stretch left in the `mlx_buffer_cache`.
    fn settle_read_stretch(
        &self,
        request_id: RequestId,
        request: &mut Inkling2EngineRequest,
        stretch: PromptStretch,
    ) -> Result<(), InferenceEngineError> {
        let boundary_checkpoints = self.boundary_checkpoints_after(request, stretch)?;
        prompt_reading_steps::publish_and_advance_durable_prefill_state(
            self,
            request,
            stretch,
            boundary_checkpoints,
        )?;
        prompt_reading_steps::reclaim_mlx_buffer_cache_after_prefill_chunk(
            self, request_id, request, stretch,
        )
    }

    /// The boundary a stretch ends on, when it ends on one. Blocks are a
    /// whole number of prompt chunks and a chunk never crosses a block
    /// boundary, so a stretch completes at most one block, at its end; the
    /// request's memory is read there, after the stretch.
    fn boundary_checkpoints_after(
        &self,
        request: &mut Inkling2EngineRequest,
        stretch: PromptStretch,
    ) -> Result<Vec<AstroSsdPromptCacheBoundaryCheckpoint>, InferenceEngineError> {
        let mut boundary_checkpoints = Vec::new();
        let Some(astro_ssd_prompt_cache) = self.core.astro_ssd_prompt_cache.as_ref() else {
            return Ok(boundary_checkpoints);
        };
        let block_token_count = astro_ssd_prompt_cache.model_contract.block_token_count();
        if !request.can_use_astro_ssd_prompt_cache
            || !stretch.prefill_end.is_multiple_of(block_token_count)
        {
            return Ok(boundary_checkpoints);
        }
        let stretch_token_count = stretch.token_count();
        record_astro_ssd_prompt_cache_boundary_checkpoint(
            self.core.loaded_model()?.runtime(),
            request,
            stretch_token_count,
            &[stretch_token_count],
            &mut boundary_checkpoints,
        )?;
        Ok(boundary_checkpoints)
    }

    fn read_prompt_stretch(
        &self,
        active_request: &mut Inkling2EngineRequest,
        read_stretch: PromptStretch,
        prompt_token_count: usize,
    ) -> Result<(), InferenceEngineError> {
        let model = self.core.loaded_model()?;
        let stretch_token_ids = active_request.input_token_ids
            [read_stretch.prefill_start..read_stretch.prefill_end]
            .to_vec();
        let tap_layer_ids =
            text_generation::speculative::speculative_decode_driver::prepare_prompt_stretch_tap_capture(
                model,
                active_request,
                read_stretch.prefill_start,
                read_stretch.token_count(),
                prompt_token_count,
                super::speculative_drafting::MAX_PROMPT_TAP_HORIZON_ROWS,
            )
            .map(|(ids, _)| ids)
            .unwrap_or_default();
        let first_tap_position = i32::try_from(active_request.next_position_tokens).unwrap_or(0);
        let captured_taps = if read_stretch.prefill_end < prompt_token_count {
            model.read_prompt_chunk_with_taps(active_request, &stretch_token_ids, &tap_layer_ids)?
        } else {
            let (final_logits, taps) = model.next_token_logits_with_taps(
                active_request,
                &stretch_token_ids,
                &tap_layer_ids,
            )?;
            let first_reply_token = active_request.build_generated_token(model, &final_logits)?;
            model
                .async_evaluate_generation(
                    &first_reply_token,
                    &active_request.request_decoder_state,
                )
                .map_err(InferenceEngineError::from)?;
            active_request.set_pending_generated_token(first_reply_token);
            taps
        };
        if !tap_layer_ids.is_empty() {
            text_generation::speculative::speculative_decode_driver::append_prompt_stretch_taps(
                model,
                active_request,
                &captured_taps,
                first_tap_position,
                super::speculative_drafting::MAX_PROMPT_TAP_HORIZON_ROWS,
            );
        }
        Ok(())
    }
}
