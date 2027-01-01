//! Request admission, `astro_ssd_prompt_cache` prefix restore, and multimodal
//! vision encoding for [`HybridTextInferenceExecution`].

use engine_core::astro_ssd_prompt_cache::block_causal_input::AstroSsdPromptCacheBlockCausalInput;
use engine_core::inference_engine::{
    EngineGenerationStart, InferenceEngineError, LoadProgressReporter,
};
use ipc_protocol::WorkerPromptProcessingPhase;
use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::PerformanceAttribution;

use super::backend::HybridServingBackend;
use super::engine::{HybridRequestExtension, HybridTextInferenceExecution};
use crate::astro_ssd_prompt_cache_visual_identity::plan_visual_block_causal_inputs;
use crate::decoder_state::RequestDecoderStateStack;
use crate::engine_errors::{fatal_engine_error, fatal_runtime_error, invalid_request_error};
use crate::generation_loop::astro_ssd_prompt_cache_restore;
use crate::generation_loop::engine_request_installation::{
    AdmittedGenerationSession, new_engine_request,
};
use crate::generation_loop::generation_request_validation;
use crate::generation_loop::generation_start_steps;
use crate::generation_loop::generation_visual_embedding_validation::{
    count_image_pad_placeholder_tokens, validate_precomputed_visual_embedding_buffer_size,
    validate_precomputed_visual_embedding_row_counts,
};
use crate::model::TextServingModel;
use crate::request::TextInferenceRequest;

impl<B: HybridServingBackend> HybridTextInferenceExecution<B> {
    pub fn start_generation(
        &mut self,
        inference_request: TextInferenceRequest,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        self.start_generation_with_progress_impl(
            inference_request,
            &LoadProgressReporter::default(),
        )
    }

    pub(super) fn start_generation_with_progress_impl(
        &mut self,
        mut inference_request: TextInferenceRequest,
        progress_reporter: &LoadProgressReporter,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        let mut performance_attribution = {
            let taken = inference_request.take_performance_attribution();
            generation_start_steps::ensure_no_active_generation(self, &inference_request, taken)?
        };
        let limits = self.core.generation_request_limits();
        let _reserved_ctx = generation_request_validation::validate_generation_request_and_resolve_reserved_context(
            &limits,
            &inference_request,
        )?;
        let thinking_budget_state = generation_start_steps::build_thinking_budget_state(
            self.core.think_end_token_id,
            &inference_request,
        )?;
        let sampling_strategy = inference_request.sampling_strategy();
        let random_state =
            generation_start_steps::resolve_sampling_random_state(self, sampling_strategy)?;
        let mut decoder_state = self.allocate_empty_decoder_state()?;
        let prompt_ids = inference_request.input_token_ids().to_vec();
        let has_prompt_cache = self.core.astro_ssd_prompt_cache.is_some();
        let allow_prompt_cache = has_prompt_cache && !inference_request.has_visual_embeddings();
        let causal_inputs = self.build_visual_block_causal_inputs(&inference_request)?;
        let restore_spec = astro_ssd_prompt_cache_restore::AstroSsdPromptCachePrefixRestore {
            request_id: inference_request.request_id(),
            prompt_token_ids: &prompt_ids,
            block_causal_inputs: &causal_inputs,
            total_context_tokens: self.core.hard_maximum_position_count,
        };
        let restored_pos =
            astro_ssd_prompt_cache_restore::restored_generation_session_position_with_progress(
                self,
                restore_spec,
                allow_prompt_cache,
                &mut decoder_state,
                &mut performance_attribution,
                progress_reporter,
            )?;
        let (visual_rows, skipped_visuals, has_visuals) = self.resolve_request_visual_embeddings(
            &inference_request,
            &prompt_ids,
            restored_pos.prefill_cursor,
            &mut performance_attribution,
            progress_reporter,
        )?;
        let req_id = inference_request.request_id();
        let pad_id = inference_request.image_pad_token_id().unwrap_or_default();
        let phase = (restored_pos.prefill_cursor < prompt_ids.len())
            .then_some(WorkerPromptProcessingPhase::Target);
        let diagnostics = restored_pos.astro_ssd_prompt_cache_diagnostics.clone();
        let restored_tokens = restored_pos.astro_ssd_prompt_cache_restored_token_count;
        let session = AdmittedGenerationSession {
            request_decoder_state: decoder_state,
            prompt_token_ids: prompt_ids,
            can_use_astro_ssd_prompt_cache: allow_prompt_cache,
            astro_ssd_prompt_cache_block_causal_inputs: causal_inputs,
            astro_ssd_prompt_cache_is_available: has_prompt_cache,
            session_position: &restored_pos,
            sampling_strategy,
            random_state,
            inference_request: &mut inference_request,
            has_visual_inputs: has_visuals,
            visual_embeddings: visual_rows,
            image_pad_token_id: pad_id,
            thinking_budget_state,
            performance_attribution,
        };
        self.core.insert_active_request(new_engine_request(
            session,
            HybridRequestExtension::default(),
        ));
        if skipped_visuals > 0
            && let Some(active) = self.core.active_request_mut(req_id)
        {
            active.consumed_visual_embedding_count = skipped_visuals;
        }
        generation_start_steps::build_generation_start_contract(
            self,
            restored_tokens,
            phase,
            diagnostics,
        )
    }

    fn allocate_empty_decoder_state(
        &self,
    ) -> Result<RequestDecoderStateStack, InferenceEngineError> {
        let loaded = self.core.loaded_model()?;
        B::empty_decoder_state(
            &loaded.model,
            self.core.full_attention_kv_state_growth_tokens,
        )
        .map_err(fatal_runtime_error)
    }

    fn build_visual_block_causal_inputs(
        &self,
        inference_request: &TextInferenceRequest,
    ) -> Result<Vec<AstroSsdPromptCacheBlockCausalInput>, InferenceEngineError> {
        let images = inference_request.processed_visual_images();
        let Some(store) = self
            .core
            .astro_ssd_prompt_cache
            .as_deref()
            .filter(|_| !images.is_empty())
        else {
            return Ok(Vec::new());
        };
        let pad_id = inference_request
            .image_pad_token_id()
            .ok_or_else(|| invalid_request_error("image request is missing image_pad_token_id"))?;
        let digests: Vec<[u8; 32]> = images.iter().map(|img| img.encoded_image_sha256).collect();
        let row_counts: Vec<usize> = images
            .iter()
            .map(|img| img.image_token_count_after_spatial_merge)
            .collect();
        let causal_plan = plan_visual_block_causal_inputs(
            B::VISUAL_BLOCK_CAUSAL_DOMAIN,
            inference_request.input_token_ids(),
            store.model_contract.block_token_count(),
            &digests,
            &row_counts,
            pad_id,
        )
        .map_err(|err| invalid_request_error(err.to_string()))?;
        Ok(causal_plan.block_causal_inputs().to_vec())
    }

    fn resolve_request_visual_embeddings(
        &mut self,
        inference_request: &TextInferenceRequest,
        prompt_token_ids: &[u32],
        restored_prefill_cursor: usize,
        performance_attribution: &mut PerformanceAttribution,
        progress_reporter: &LoadProgressReporter,
    ) -> Result<(Option<MlxArray>, usize, bool), InferenceEngineError> {
        if let Some(flat_values) = inference_request.visual_embeddings() {
            let uploaded =
                self.upload_precomputed_visual_embeddings(inference_request, flat_values)?;
            let image_pad_id = inference_request.image_pad_token_id().unwrap_or_default();
            let skipped_rows = count_image_pad_placeholder_tokens(
                &prompt_token_ids[..restored_prefill_cursor],
                image_pad_id,
            );
            return Ok((Some(uploaded), skipped_rows, true));
        }
        let processed_images = inference_request.processed_visual_images();
        if processed_images.is_empty() {
            return Ok((None, 0, false));
        }
        let image_pad_id = inference_request
            .image_pad_token_id()
            .ok_or_else(|| invalid_request_error("image request is missing image_pad_token_id"))?;
        let visual_contract = self
            .core
            .persistent_visual_embedding_model_contract
            .as_ref()
            .ok_or_else(|| invalid_request_error("this model does not accept images"))?
            .clone();
        let astro_ssd_prompt_cache = self.core.astro_ssd_prompt_cache.clone();
        let encoded_result = {
            let loaded_model = self
                .core
                .model
                .as_ref()
                .ok_or_else(|| fatal_engine_error("engine lost its loaded model"))?;
            B::encode_visual_images(
                &loaded_model.model,
                astro_ssd_prompt_cache.as_deref(),
                &mut self.core.astro_ssd_prompt_cache_counters,
                &visual_contract,
                loaded_model.compiled_elementwise_graphs(),
                inference_request.request_id(),
                processed_images,
                prompt_token_ids,
                restored_prefill_cursor,
                image_pad_id,
                performance_attribution,
                progress_reporter,
            )
        };
        if let Some(loaded_model) = self.core.model.as_mut() {
            loaded_model.release_vision_tower_after_image_request();
        }
        Ok((encoded_result?, 0, true))
    }

    fn upload_precomputed_visual_embeddings(
        &self,
        inference_request: &TextInferenceRequest,
        flat_values: &[f32],
    ) -> Result<MlxArray, InferenceEngineError> {
        let image_pad_id = inference_request
            .image_pad_token_id()
            .ok_or_else(|| invalid_request_error("image request is missing image_pad_token_id"))?;
        let pad_count =
            count_image_pad_placeholder_tokens(inference_request.input_token_ids(), image_pad_id);
        let row_count = inference_request.visual_embedding_row_count();
        validate_precomputed_visual_embedding_row_counts(pad_count, row_count, flat_values.len())
            .map_err(|validation_error| validation_error.into_generation_failure())?;
        let visual_contract = self
            .core
            .persistent_visual_embedding_model_contract
            .as_ref()
            .ok_or_else(|| invalid_request_error("this model does not accept images"))?;
        let hidden_size = visual_contract.visual_embedding_hidden_size();
        validate_precomputed_visual_embedding_buffer_size(
            row_count,
            flat_values.len(),
            hidden_size,
        )
        .map_err(|validation_error| validation_error.into_generation_failure())?;
        let runtime = self.core.loaded_model()?.runtime();
        let f32_array = runtime
            .array_from_f32(flat_values, &[row_count as i32, hidden_size as i32])
            .map_err(fatal_runtime_error)?;
        runtime
            .astype(&f32_array, MlxDtype::BFloat16)
            .map_err(fatal_runtime_error)
    }
}
