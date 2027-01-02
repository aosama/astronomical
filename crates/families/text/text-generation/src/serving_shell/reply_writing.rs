//! Plain 1-token reply writing, early successor submission, finalization,
//! memory-governance hooks, and `astro_ssd_prompt_cache` retry reclamation
//! for [`HybridTextInferenceExecution`].

use std::time::Instant;

use engine_core::inference_engine::{GeneratedToken, GenerationFinalization, InferenceEngineError};
use ipc_protocol::{RequestDraftingStatistics, RequestId};
use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::{PerformanceAttribution, PerformanceAttributionOutcome};
use runtime_integration::MlxMemorySnapshot;

use super::backend::HybridServingBackend;
use super::engine::{HybridEngineRequest, HybridTextInferenceExecution};
use super::loaded_model::HybridLoadedModel;
use super::prompt_reading::MAX_MULTI_STRETCH_PROMPT_TAP_ROWS;
use crate::astro_ssd_prompt_cache_capture::TextAstroSsdPromptCacheCapture;
use crate::speculative::speculative_decode_driver;
use crate::decoder_state::RequestDecoderStateStack;
use crate::engine_errors::{fatal_engine_error, fatal_runtime_error};
use crate::generation_loop::astro_ssd_prompt_cache_restore::TextAstroSsdPromptCacheRestoreHooks;
use crate::generation_loop::decode_step::{ActiveRequestAdvance, TextDecodeStepHooks};
use crate::generation_loop::forward_memory_governance::{
    TextForwardKind, TextForwardMemoryGovernance,
};
use crate::generation_loop::generation_finalization_steps::TextFinalizationHooks;
use crate::generation_loop::input_injection::TextInputInjectionHooks;
use crate::generation_loop::request_end::{self, TextRequestEndHooks};
use crate::layers::hybrid_model::{
    HybridLayerForwardModel, HybridTapCaptureSpec, embed_hybrid_tokens,
    forward_hybrid_serving_stretch,
};
use crate::model::TextServingModel;
use crate::model::text_model::TextModel;

impl<B: HybridServingBackend> TextDecodeStepHooks for HybridTextInferenceExecution<B> {
    fn advance_prompt_prefill_if_pending(
        &mut self,
        request_id: RequestId,
        active_request: &mut HybridEngineRequest,
    ) -> Result<Option<GeneratedToken>, InferenceEngineError> {
        Self::advance_prompt_prefill_if_pending(self, request_id, active_request)
    }

    fn begin_generation_preparation(
        &mut self,
        _request_id: RequestId,
        active_request: &mut HybridEngineRequest,
    ) -> Result<Option<ActiveRequestAdvance>, InferenceEngineError> {
        if active_request.generation_preparation_announced {
            return Ok(None);
        }
        active_request.generation_preparation_announced = true;
        let (expert_residency, mlx_memory_telemetry) = match self
            .core
            .model
            .as_ref()
            .filter(|loaded| B::expert_count(&loaded.model) > 0)
        {
            Some(loaded) => {
                let snap = loaded.memory_snapshot_for_telemetry()?;
                let (res, tel) = crate::generation_loop::generation_finalization_steps::idle_mlx_memory_telemetry_for_snapshot(
                    self, loaded, &snap,
                )?;
                (Some(res), Some(tel))
            }
            None => (None, None),
        };
        Ok(Some(ActiveRequestAdvance::Continue(
            GeneratedToken::GenerationPreparationStarted {
                expert_residency,
                mlx_memory_telemetry,
            },
        )))
    }

    fn advance_drafted_generation_if_admitted(
        &mut self,
        _request_id: RequestId,
        active_request: &mut HybridEngineRequest,
        forced_thinking_transition_token_id: Option<u32>,
    ) -> Result<Option<ActiveRequestAdvance>, InferenceEngineError> {
        speculative_decode_driver::advance_draft_tree_if_admitted(
            &self.core,
            active_request,
            forced_thinking_transition_token_id,
        )
    }

    fn submit_successor_before_reply_token_read(
        &mut self,
        active_request: &mut HybridEngineRequest,
        current_generated_token: &MlxArray,
        is_forced_thinking_transition: bool,
    ) -> Result<Option<(MlxArray, MlxMemorySnapshot)>, InferenceEngineError> {
        let loaded = self.core.loaded_model()?;
        if !can_submit_early_successor(loaded, active_request, is_forced_thinking_transition) {
            return Ok(None);
        }
        let signed_token_array = loaded
            .runtime()
            .astype(current_generated_token, MlxDtype::Int32)
            .map_err(fatal_runtime_error)?;
        let embedded = loaded.model.embed_token_array(&signed_token_array)?;
        B::begin_decode_forward_of_rows(&loaded.model, 1);
        let stretch_result = forward_hybrid_serving_stretch(
            &loaded.model,
            embedded,
            1,
            active_request.next_position_tokens,
            &mut active_request.request_decoder_state,
            None,
            None,
            true,
            &mut active_request.performance_attribution,
        );
        B::end_decode_forward(&loaded.model);
        let logits = stretch_result?
            .final_logits
            .ok_or_else(|| fatal_engine_error("early successor forward produced no logits"))?;
        active_request.advance_position(1)?;
        let next_generated_token = active_request.build_generated_token(loaded, &logits)?;
        loaded
            .async_evaluate_generation(&next_generated_token, &active_request.request_decoder_state)
            .map_err(InferenceEngineError::from)?;
        Ok(Some((
            next_generated_token,
            loaded.memory_snapshot_for_telemetry()?,
        )))
    }

    fn decode_first_token_from_final_prompt(
        &mut self,
        _request_id: RequestId,
        active_request: &mut HybridEngineRequest,
        final_prompt_index: usize,
        first_decode_forward_started_at: &mut Option<Instant>,
    ) -> Result<MlxArray, InferenceEngineError> {
        let loaded = self.core.loaded_model()?;
        let final_prompt_token_id = active_request.input_token_ids[final_prompt_index];
        *first_decode_forward_started_at = Some(Instant::now());
        B::begin_decode_forward_of_rows(&loaded.model, 1);
        let logits_result = loaded.build_forward_chunk_with_performance_attribution(
            &[final_prompt_token_id],
            active_request.next_position_tokens,
            &mut active_request.request_decoder_state,
            &mut active_request.performance_attribution,
        );
        B::end_decode_forward(&loaded.model);
        let logits = logits_result?;
        active_request.advance_position(1)?;
        active_request
            .turn_checkpoints
            .committed_token_ids
            .push(final_prompt_token_id);
        let first_token = active_request.build_generated_token(loaded, &logits)?;
        loaded
            .async_evaluate_generation(&first_token, &active_request.request_decoder_state)
            .map_err(InferenceEngineError::from)?;
        Ok(first_token)
    }

    fn decode_next_token(
        &mut self,
        active_request: &mut HybridEngineRequest,
        _current_generated_token: &MlxArray,
        current_generated_token_id: u32,
    ) -> Result<(MlxArray, MlxMemorySnapshot), InferenceEngineError> {
        let loaded = self.core.loaded_model()?;
        active_request.reclaim_outgrown_attention_slabs(loaded.runtime())?;
        let paused_tap_ids =
            speculative_decode_driver::paused_plain_token_tap_ids(&self.core, active_request);
        let tap_spec = paused_tap_ids.as_deref().map(|ids| HybridTapCaptureSpec {
            tap_layer_ids: ids,
            keep_from_token_offset: 0,
        });
        let initial_hidden = embed_hybrid_tokens(&loaded.model, &[current_generated_token_id])?;
        B::begin_decode_forward_of_rows(&loaded.model, 1);
        let stretch_result = forward_hybrid_serving_stretch(
            &loaded.model,
            initial_hidden,
            1,
            active_request.next_position_tokens,
            &mut active_request.request_decoder_state,
            None,
            tap_spec,
            true,
            &mut active_request.performance_attribution,
        );
        B::end_decode_forward(&loaded.model);
        let outcome = stretch_result?;
        speculative_decode_driver::hand_paused_plain_token_taps(
            &self.core,
            active_request,
            current_generated_token_id,
            &outcome.captured_layer_taps,
            outcome.first_tap_position,
            MAX_MULTI_STRETCH_PROMPT_TAP_ROWS,
        );
        let logits = outcome
            .final_logits
            .ok_or_else(|| fatal_engine_error("plain decode forward produced no logits"))?;
        active_request.advance_position(1)?;
        active_request.record_committed_tokens_and_maybe_capture_thinking_end(
            &[current_generated_token_id],
            self.core.think_end_token_id,
            false,
        );
        let next_generated_token = active_request.build_generated_token(loaded, &logits)?;
        loaded
            .async_evaluate_generation(&next_generated_token, &active_request.request_decoder_state)
            .map_err(InferenceEngineError::from)?;
        Ok((
            next_generated_token,
            loaded.memory_snapshot_for_telemetry()?,
        ))
    }
}

fn can_submit_early_successor<B: HybridServingBackend>(
    loaded: &HybridLoadedModel<B>,
    active_request: &HybridEngineRequest,
    is_forced_thinking_transition: bool,
) -> bool {
    loaded.policy.enable_early_successor_submission
        && active_request.engine_extension.drafting.is_none()
        && !is_forced_thinking_transition
        && active_request.structured_generation.is_none()
        && active_request.repetition_penalty_thousandths == 1_000
        && active_request
            .remaining_thinking_tokens_after_next()
            .is_none_or(|remaining| remaining > 1)
        && u32::from(active_request.generated_token_count) + 1
            < u32::from(active_request.maximum_output_tokens)
}

impl<B: HybridServingBackend> TextFinalizationHooks for HybridTextInferenceExecution<B> {
    fn measured_prompt_mlx_working_buffer_bytes(&self) -> Option<u64> {
        None
    }

    fn finalize_generation_request(
        &mut self,
        req: HybridEngineRequest,
        outcome: PerformanceAttributionOutcome,
        err_msg: Option<&'static str>,
    ) -> GenerationFinalization {
        request_end::finalize_generation_request(self, req, outcome, err_msg)
    }
}

impl<B: HybridServingBackend> TextRequestEndHooks for HybridTextInferenceExecution<B> {
    type ReplyRecord = RequestDraftingStatistics;
    fn take_reply_record(&mut self, req: &mut HybridEngineRequest) -> RequestDraftingStatistics {
        speculative_decode_driver::collect_reply_drafting_statistics(&self.core, req)
    }
    fn attach_reply_record(
        fin: GenerationFinalization,
        rec: RequestDraftingStatistics,
    ) -> GenerationFinalization {
        fin.with_drafting_statistics(rec)
    }
}

impl<B: HybridServingBackend> TextForwardMemoryGovernance for HybridTextInferenceExecution<B> {
    type ForwardInProgress = ();
    fn begin_governed_forward(
        &mut self,
        _: TextForwardKind,
        _: &RequestDecoderStateStack,
    ) -> Result<(), InferenceEngineError> {
        Ok(())
    }
    fn complete_governed_forward(
        &self,
        (): (),
        _: u64,
        _: &mut PerformanceAttribution,
    ) -> Result<MlxMemorySnapshot, InferenceEngineError> {
        self.core.loaded_model()?.memory_snapshot_for_telemetry()
    }
}

impl<B: HybridServingBackend> TextInputInjectionHooks for HybridTextInferenceExecution<B> {
    fn prepare_for_injected_input(
        &mut self,
        _: &mut HybridEngineRequest,
        _: usize,
    ) -> Result<(), InferenceEngineError> {
        Ok(())
    }
}

impl<B: HybridServingBackend> TextAstroSsdPromptCacheRestoreHooks
    for HybridTextInferenceExecution<B>
{
}

impl<B: HybridServingBackend> TextAstroSsdPromptCacheCapture for HybridTextInferenceExecution<B> {
    fn reclaim_before_publication_retry(
        &self,
        loaded_model: &HybridLoadedModel<B>,
        _active_request: &mut HybridEngineRequest,
        active_memory_deficit_bytes: usize,
    ) -> Result<(), InferenceEngineError> {
        B::reclaim_before_prompt_cache_retry(&loaded_model.model, active_memory_deficit_bytes);
        Ok(())
    }
}
