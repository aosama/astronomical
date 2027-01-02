//! Starting a request: the shared checks, an empty memory, and the active
//! request the loop then advances.

use engine_core::InferenceEngineError;
use engine_core::astro_ssd_prompt_cache::block_causal_input::AstroSsdPromptCacheBlockCausalInput;
use engine_core::inference_engine::contract::EngineGenerationStart;
use ipc_protocol::WorkerPromptProcessingPhase;
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use text_generation::RequestDecoderStateStack;
use text_generation::TextInferenceRequest;
use text_generation::ThinkingBudgetState;
use text_generation::astro_ssd_prompt_cache_visual_identity::plan_visual_block_causal_inputs;
use text_generation::engine_errors::{
    fatal_engine_error, fatal_runtime_error, invalid_request_error,
};
use text_generation::generation_loop::astro_ssd_prompt_cache_restore;
use text_generation::generation_loop::engine_request_installation::{
    AdmittedGenerationSession, new_engine_request,
};
use text_generation::generation_loop::generation_request_validation;

use text_generation::generation_loop::generation_start_steps;
use text_generation::model::TextServingModel;

use super::engine::Inkling2InferenceExecution;
use super::picture_tower::SavedPictureRows;
use super::speculative_drafting::Inkling2RequestExtension;

/// The domain Inkling 2 names its picture blocks under, which keeps them
/// apart from every other family's.
const INKLING2_PICTURE_BLOCK_DOMAIN: &[u8] = b"astronomical-inkling2-picture-block-v1";

impl Inkling2InferenceExecution {
    pub(super) fn start_generation(
        &mut self,
        mut inference_request: TextInferenceRequest,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        let mut performance_attribution = self.admit_only_request(&mut inference_request)?;
        let (reserved_context_tokens, thinking_budget_state) =
            self.checked_request(&inference_request)?;
        let sampling_strategy = inference_request.sampling_strategy();
        let random_state =
            generation_start_steps::resolve_sampling_random_state(self, sampling_strategy)?;
        // The loop's checks know the context window. Only this family knows
        // what reading the prompt and its pictures costs in memory. Pictures
        // run last, so a request refused for any other reason costs none of
        // the tower's time.
        let picture_rows = self.admitted_picture_rows(&inference_request)?;
        let mut request_decoder_state = self.fresh_request_decoder_state()?;
        let prompt_token_ids = inference_request.input_token_ids().to_vec();
        let astro_ssd_prompt_cache_is_available = self.core.astro_ssd_prompt_cache.is_some();
        let can_use_astro_ssd_prompt_cache = astro_ssd_prompt_cache_is_available;
        let block_causal_inputs = self.picture_block_causal_inputs(&inference_request)?;
        let session_position =
            astro_ssd_prompt_cache_restore::restored_generation_session_position(
                self,
                astro_ssd_prompt_cache_restore::AstroSsdPromptCachePrefixRestore {
                    request_id: inference_request.request_id(),
                    prompt_token_ids: &prompt_token_ids,
                    block_causal_inputs: &block_causal_inputs,
                    total_context_tokens: reserved_context_tokens,
                },
                can_use_astro_ssd_prompt_cache,
                &mut request_decoder_state,
                &mut performance_attribution,
            )?;
        let restored_prompt_prefix_token_count =
            session_position.astro_ssd_prompt_cache_restored_token_count;
        let restored_prefill_cursor = session_position.prefill_cursor;
        let initial_prompt_processing_phase = (session_position.prefill_cursor
            < prompt_token_ids.len())
        .then_some(WorkerPromptProcessingPhase::Target);
        let astro_ssd_prompt_cache_diagnostics =
            session_position.astro_ssd_prompt_cache_diagnostics.clone();
        let request_id = inference_request.request_id();
        let image_pad_token_id = inference_request.image_pad_token_id().unwrap_or_default();
        self.core.insert_active_request(new_engine_request(
            AdmittedGenerationSession {
                request_decoder_state,
                prompt_token_ids,
                can_use_astro_ssd_prompt_cache,
                astro_ssd_prompt_cache_block_causal_inputs: block_causal_inputs,
                astro_ssd_prompt_cache_is_available,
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
            Inkling2RequestExtension::default(),
        ));
        self.skip_restored_picture_rows(request_id, image_pad_token_id, restored_prefill_cursor);
        generation_start_steps::build_generation_start_contract(
            self,
            restored_prompt_prefix_token_count,
            initial_prompt_processing_phase,
            astro_ssd_prompt_cache_diagnostics,
        )
    }

    /// Each prompt block's picture identity: the pictures whose rows stand
    /// in its image tokens, so a block saved for one picture is never put
    /// back for another. Empty for a request without pictures, or with no
    /// `astro_ssd_prompt_cache` to save its blocks in.
    fn picture_block_causal_inputs(
        &self,
        inference_request: &TextInferenceRequest,
    ) -> Result<Vec<AstroSsdPromptCacheBlockCausalInput>, InferenceEngineError> {
        let processed_images = inference_request.processed_visual_images();
        let (Some(astro_ssd_prompt_cache), Some(image_token_id)) = (
            self.core.astro_ssd_prompt_cache.as_deref(),
            inference_request.image_pad_token_id(),
        ) else {
            return Ok(Vec::new());
        };
        let mut picture_digests = Vec::with_capacity(processed_images.len());
        let mut picture_row_counts = Vec::with_capacity(processed_images.len());
        for processed_image in processed_images {
            picture_digests.push(processed_image.encoded_image_sha256);
            picture_row_counts.push(processed_image.image_token_count_after_spatial_merge);
        }
        let plan = plan_visual_block_causal_inputs(
            INKLING2_PICTURE_BLOCK_DOMAIN,
            inference_request.input_token_ids(),
            astro_ssd_prompt_cache.model_contract.block_token_count(),
            &picture_digests,
            &picture_row_counts,
            image_token_id,
        )
        .map_err(|plan_error| invalid_request_error(plan_error.to_string()))?;
        Ok(plan.block_causal_inputs().to_vec())
    }

    /// A restored prefix's image tokens already read their pictures' rows,
    /// so the prompt's first new chunk starts after them.
    fn skip_restored_picture_rows(
        &mut self,
        request_id: ipc_protocol::RequestId,
        image_token_id: u32,
        restored_prefill_cursor: usize,
    ) {
        let Some(active_request) = self.core.active_request_mut(request_id) else {
            return;
        };
        let restored_tokens = &active_request.input_token_ids[..restored_prefill_cursor];
        let mut restored_image_token_count = 0_usize;
        for token_id in restored_tokens {
            if *token_id == image_token_id {
                restored_image_token_count += 1;
            }
        }
        active_request.consumed_visual_embedding_count = restored_image_token_count;
    }

    /// The shared checks of a new request: its context fits, and its
    /// thinking budget, if any, is one the loop can keep.
    fn checked_request(
        &self,
        inference_request: &TextInferenceRequest,
    ) -> Result<(usize, ThinkingBudgetState), InferenceEngineError> {
        let reserved_context_tokens =
            generation_request_validation::validate_generation_request_and_resolve_reserved_context(
                &self.core.generation_request_limits(),
                inference_request,
            )?;
        let thinking_budget_state = generation_start_steps::build_thinking_budget_state(
            self.core.think_end_token_id,
            inference_request,
        )?;
        Ok((reserved_context_tokens, thinking_budget_state))
    }

    /// A new request's state: the shell's stack with this family's empty
    /// memory on it.
    fn fresh_request_decoder_state(
        &self,
    ) -> Result<RequestDecoderStateStack, InferenceEngineError> {
        self.core
            .loaded_model()?
            .new_request_decoder_state(self.core.full_attention_kv_state_growth_tokens)
            .map_err(fatal_runtime_error)
    }

    /// Refuses a request whose prompt or pictures cannot be read under the
    /// limit now in force, then runs its pictures through the tower and lets
    /// the tower go, whether or not the pictures could be read.
    fn admitted_picture_rows(
        &mut self,
        inference_request: &TextInferenceRequest,
    ) -> Result<Option<MlxArray>, InferenceEngineError> {
        self.core.loaded_model()?.admit_request(inference_request)?;
        let core = &mut self.core;
        let saved_picture_rows = match (
            core.astro_ssd_prompt_cache.as_deref(),
            core.persistent_visual_embedding_model_contract.as_ref(),
        ) {
            (Some(astro_ssd_prompt_cache), Some(model_contract)) => Some(SavedPictureRows {
                astro_ssd_prompt_cache,
                model_contract,
            }),
            _ => None,
        };
        let loaded_model = core
            .model
            .as_mut()
            .ok_or_else(|| fatal_engine_error("engine lost its loaded model"))?;
        let picture_rows = loaded_model.picture_rows_of(inference_request, saved_picture_rows);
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
