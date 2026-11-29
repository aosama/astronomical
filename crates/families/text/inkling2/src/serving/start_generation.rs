//! Starting a request: the shared checks, an empty decoder state, and the
//! active request the loop then advances.

use engine_core::InferenceEngineError;
use engine_core::inference_engine::contract::EngineGenerationStart;
use ipc_protocol::WorkerPromptProcessingPhase;
use model_primitives::PerformanceAttribution;
use text_generation::engine_errors::fatal_runtime_error;
use text_generation::generation_loop::engine_request_installation::{
    AdmittedGenerationSession, new_engine_request,
};
use text_generation::generation_loop::generation_request_validation;
use text_generation::generation_loop::generation_session_position::derive_generation_session_position;
use text_generation::generation_loop::generation_start_steps;
use text_generation::model::TextServingModel;
use text_generation::{RequestDecoderStateStack, TextInferenceRequest};

use super::engine_state::{Inkling2InferenceExecution, Inkling2RequestExtension};

impl Inkling2InferenceExecution {
    pub(super) fn start_generation(
        &mut self,
        mut inference_request: TextInferenceRequest,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        let performance_attribution = self.admit_only_request(&mut inference_request)?;
        let request_limits = self.core.generation_request_limits();
        generation_request_validation::validate_generation_request_and_resolve_reserved_context(
            &request_limits,
            &inference_request,
        )?;
        let thinking_budget_state = generation_start_steps::build_thinking_budget_state(
            self.core.think_end_token_id,
            &inference_request,
        )?;
        let sampling_strategy = inference_request.sampling_strategy();
        let random_state =
            generation_start_steps::resolve_sampling_random_state(self, sampling_strategy)?;
        let request_decoder_state = self.empty_request_decoder_state()?;
        let prompt_token_ids = inference_request.input_token_ids().to_vec();
        // Nothing is restored: the whole prompt is read, from its first token.
        let session_position = derive_generation_session_position(None);
        let image_pad_token_id = inference_request.image_pad_token_id().unwrap_or_default();
        self.core.active_request = Some(new_engine_request(
            AdmittedGenerationSession {
                request_decoder_state,
                prompt_token_ids,
                can_use_astro_ssd_prompt_cache: false,
                astro_ssd_prompt_cache_block_causal_inputs: Vec::new(),
                astro_ssd_prompt_cache_is_available: false,
                session_position: &session_position,
                sampling_strategy,
                random_state,
                inference_request: &mut inference_request,
                visual_embeddings: None,
                has_visual_inputs: false,
                image_pad_token_id,
                thinking_budget_state,
                performance_attribution,
            },
            Inkling2RequestExtension,
        ));
        generation_start_steps::build_generation_start_contract(
            self,
            0,
            Some(WorkerPromptProcessingPhase::Target),
            None,
        )
    }

    /// Refuses a request while another is active, and takes the request's
    /// performance attribution so it lives on in the engine's request.
    fn admit_only_request(
        &mut self,
        inference_request: &mut TextInferenceRequest,
    ) -> Result<PerformanceAttribution, InferenceEngineError> {
        let request_attribution = inference_request.take_performance_attribution();
        generation_start_steps::ensure_no_active_generation(
            self,
            inference_request,
            request_attribution,
        )
    }

    fn empty_request_decoder_state(
        &self,
    ) -> Result<RequestDecoderStateStack, InferenceEngineError> {
        let visit_layout = self.core.loaded_model()?.astro_decoder_state_cache_layout();
        let growth_tokens = self.core.full_attention_kv_state_growth_tokens;
        let empty_state = RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(visit_layout, growth_tokens);
        empty_state.map_err(fatal_runtime_error)
    }
}
