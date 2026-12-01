//! Starting a request: the shared checks, an empty memory, and the active
//! request the loop then advances.

use engine_core::InferenceEngineError;
use engine_core::inference_engine::contract::EngineGenerationStart;
use ipc_protocol::WorkerPromptProcessingPhase;
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use text_generation::TextInferenceRequest;
use text_generation::engine_errors::{fatal_engine_error, fatal_runtime_error};
use text_generation::generation_loop::engine_request_installation::{
    AdmittedGenerationSession, new_engine_request,
};
use text_generation::generation_loop::generation_request_validation;
use text_generation::generation_loop::generation_session_position::derive_generation_session_position;
use text_generation::generation_loop::generation_start_steps;
use text_generation::model::TextServingModel;

use super::engine::Inkling2InferenceExecution;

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
        // The loop's checks know the context window. Only this family knows
        // what reading the prompt and its pictures costs in memory. Pictures
        // run last, so a request refused for any other reason costs none of
        // the tower's time.
        let picture_rows = self.admitted_picture_rows(&inference_request)?;
        let request_decoder_state = self
            .core
            .loaded_model()?
            .new_request_decoder_state(self.core.full_attention_kv_state_growth_tokens)
            .map_err(fatal_runtime_error)?;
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
                has_visual_inputs: picture_rows.is_some(),
                visual_embeddings: picture_rows,
                image_pad_token_id,
                thinking_budget_state,
                performance_attribution,
            },
            (),
        ));
        generation_start_steps::build_generation_start_contract(
            self,
            0,
            Some(WorkerPromptProcessingPhase::Target),
            None,
        )
    }

    /// Refuses a request whose prompt or pictures cannot be read under the
    /// limit now in force, then runs its pictures through the tower and lets
    /// the tower go, whether or not the pictures could be read.
    fn admitted_picture_rows(
        &mut self,
        inference_request: &TextInferenceRequest,
    ) -> Result<Option<MlxArray>, InferenceEngineError> {
        self.core.loaded_model()?.admit_request(inference_request)?;
        let loaded_model = self
            .core
            .model
            .as_mut()
            .ok_or_else(|| fatal_engine_error("engine lost its loaded model"))?;
        let picture_rows = loaded_model.picture_rows_of(inference_request);
        loaded_model.release_vision_tower_after_image_request();
        picture_rows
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
}
