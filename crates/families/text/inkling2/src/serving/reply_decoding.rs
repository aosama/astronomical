//! Writing the reply: one forward a token.

use std::time::Instant;

use engine_core::InferenceEngineError;
use engine_core::inference_engine::contract::GeneratedToken;
use ipc_protocol::RequestId;
use mlx_bridge::MlxArray;
use runtime_integration::MlxMemorySnapshot;
use text_generation::engine_errors::fatal_engine_error;
use text_generation::generation_loop::decode_step::{ActiveRequestAdvance, TextDecodeStepHooks};
use text_generation::model::text_model::TextModel;

use super::engine_state::{
    Inkling2EngineRequest, Inkling2InferenceExecution, forward_request_tokens,
};

impl TextDecodeStepHooks for Inkling2InferenceExecution {
    fn advance_prompt_prefill_if_pending(
        &mut self,
        request_id: RequestId,
        active_request: &mut Inkling2EngineRequest,
    ) -> Result<Option<GeneratedToken>, InferenceEngineError> {
        Inkling2InferenceExecution::advance_prompt_prefill_if_pending(
            self,
            request_id,
            active_request,
        )
    }

    /// Tells the client the prompt is read. Nothing else needs preparing:
    /// every expert is already in memory.
    fn begin_generation_preparation(
        &mut self,
        _request_id: RequestId,
        active_request: &mut Inkling2EngineRequest,
    ) -> Result<Option<ActiveRequestAdvance>, InferenceEngineError> {
        if active_request.generation_preparation_announced {
            return Ok(None);
        }
        active_request.generation_preparation_announced = true;
        Ok(Some(ActiveRequestAdvance::Continue(
            GeneratedToken::GenerationPreparationStarted {
                expert_residency: None,
                mlx_memory_telemetry: None,
            },
        )))
    }

    /// The last prompt chunk always samples the first reply token, and no
    /// prompt is restored already read, so this path has no caller. Running
    /// the last prompt token again here would store it twice.
    fn decode_first_token_from_final_prompt(
        &mut self,
        _request_id: RequestId,
        _active_request: &mut Inkling2EngineRequest,
        _final_prompt_index: usize,
        _first_decode_forward_started_at: &mut Option<Instant>,
    ) -> Result<MlxArray, InferenceEngineError> {
        Err(fatal_engine_error(
            "the reply was asked to begin before the prompt's last chunk sampled its first token",
        ))
    }

    fn decode_next_token(
        &mut self,
        active_request: &mut Inkling2EngineRequest,
        _current_generated_token: &MlxArray,
        current_generated_token_id: u32,
    ) -> Result<(MlxArray, MlxMemorySnapshot), InferenceEngineError> {
        let model = self.core.loaded_model()?;
        let next_logits =
            forward_request_tokens(model, active_request, &[current_generated_token_id])?;
        active_request.advance_position(1)?;
        let next_generated_token = active_request.build_generated_token(model, &next_logits)?;
        model
            .async_evaluate_generation(&next_generated_token, &active_request.request_decoder_state)
            .map_err(InferenceEngineError::from)?;
        Ok((next_generated_token, model.memory_snapshot_for_telemetry()?))
    }
}
