//! Reading the prompt, one chunk an engine step.

use std::time::Instant;

use engine_core::InferenceEngineError;
use engine_core::inference_engine::contract::GeneratedToken;
use ipc_protocol::RequestId;
use text_generation::generation_loop::prompt_reading_steps::{
    self, PromptStretch, PromptStretchTiming,
};
use text_generation::model::text_model::TextModel;

use super::engine_state::{
    Inkling2EngineRequest, Inkling2InferenceExecution, forward_request_tokens,
};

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

    /// Moves the request past a stretch it has read and gives back what the
    /// stretch left in the `mlx_buffer_cache`. No block is saved: the
    /// `astro_ssd_prompt_cache` does not carry visit state yet.
    fn settle_read_stretch(
        &self,
        request_id: RequestId,
        request: &mut Inkling2EngineRequest,
        stretch: PromptStretch,
    ) -> Result<(), InferenceEngineError> {
        let no_boundary_checkpoints = Vec::new();
        prompt_reading_steps::publish_and_advance_durable_prefill_state(
            self,
            request,
            stretch,
            no_boundary_checkpoints,
        )?;
        prompt_reading_steps::reclaim_mlx_buffer_cache_after_prefill_chunk(
            self, request_id, request, stretch,
        )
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
        if read_stretch.prefill_end < prompt_token_count {
            return model
                .prefill_chunk_with_performance_attribution(
                    &stretch_token_ids,
                    active_request.next_position_tokens,
                    &mut active_request.request_decoder_state,
                    &mut active_request.performance_attribution,
                )
                .map_err(InferenceEngineError::from);
        }
        let final_logits = forward_request_tokens(model, active_request, &stretch_token_ids)?;
        let first_reply_token = active_request.build_generated_token(model, &final_logits)?;
        model
            .async_evaluate_generation(&first_reply_token, &active_request.request_decoder_state)
            .map_err(InferenceEngineError::from)?;
        active_request.set_pending_generated_token(first_reply_token);
        Ok(())
    }
}
