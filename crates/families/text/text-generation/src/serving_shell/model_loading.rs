//! Owner-thread model loading, paired DFlash2 drafter + two-tier shortlist
//! installation, `astro_ssd_prompt_cache` quota-bounded contract resolution,
//! and live MLX memory-ceiling governance for [`HybridTextInferenceExecution`].

use engine_core::astro_ssd_prompt_cache::quota_bounded_contract::resolve_quota_bounded_astro_ssd_prompt_cache_contract;
use engine_core::inference_engine::{EngineLoadResult, InferenceEngineError, LoadProgressReporter};
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

use super::backend::HybridServingBackend;
use super::engine::HybridTextInferenceExecution;
use super::loaded_model::HybridLoadedModel;
use crate::engine_errors::{fatal_engine_error, fatal_runtime_error};
use crate::generation_loop::mlx_memory_limit_change::TextMlxMemoryLimitHooks;
use crate::generation_loop::model_loading_lifecycle::TextModelLoadingHooks;
use crate::generation_loop::model_loading_steps::AstroSsdPromptCacheContractResolver;
use crate::generation_loop::serving_artifact::TextServingArtifact;
use crate::layers::hybrid_model::HybridLayerForwardModel;
use crate::model::TextServingModel;
use crate::model::model_chunking_configuration::TextModelChunkingConfiguration;
use crate::model::text_model::TextModel;
use crate::speculative::draft_model_status_report::{
    draft_load_skip_reason, draft_runtime_and_status,
};
use crate::speculative::engine_draft_runtime::SpeculativeDraftRuntime;
use crate::speculative::speculative_decode_driver::SpeculativeDecodeModel;

impl<B: HybridServingBackend> TextModelLoadingHooks for HybridTextInferenceExecution<B> {
    const ASTRO_SSD_PROMPT_CACHE_CONTRACT_RESOLVER: AstroSsdPromptCacheContractResolver =
        |model_id,
         model_revision,
         persistence_layout,
         max_ctx_tokens,
         active_limit_bytes,
         global_quota_bytes,
         block_tokens,
         stride_blocks| {
            resolve_quota_bounded_astro_ssd_prompt_cache_contract(
                &model_id,
                &model_revision,
                persistence_layout,
                max_ctx_tokens,
                active_limit_bytes,
                global_quota_bytes,
                block_tokens,
                stride_blocks,
            )
        };

    fn load_and_materialize_model(
        &mut self,
        runtime: MlxRuntime,
        mut validated_artifact: B::Artifact,
        _model_chunking: TextModelChunkingConfiguration,
        model_loading_performance_attribution: &mut PerformanceAttribution,
    ) -> Result<HybridLoadedModel<B>, InferenceEngineError> {
        let policy = B::execution_policy(&validated_artifact);
        let artifact_payload_bytes = validated_artifact.total_payload_bytes();
        let tokenizer_json_bytes = B::tokenizer_json_bytes(&validated_artifact).map(<[u8]>::to_vec);
        let active_memory_limit_bytes = runtime.memory_limits().active_memory_limit_bytes();
        let kv_growth_tokens =
            usize::try_from(self.core.full_attention_kv_state_growth_tokens).unwrap_or(256);
        let model_directory = self.core.model_directory.clone();
        let model = self.backend.load_model(
            runtime,
            &mut validated_artifact,
            &model_directory,
            active_memory_limit_bytes,
            kv_growth_tokens,
            policy,
            model_loading_performance_attribution,
        )?;
        Ok(HybridLoadedModel::new(
            model,
            policy,
            artifact_payload_bytes,
            tokenizer_json_bytes,
        ))
    }

    fn prepare_loaded_model(
        &mut self,
        loaded_model: &mut HybridLoadedModel<B>,
        model_loading_performance_attribution: &mut PerformanceAttribution,
        _progress_reporter: &LoadProgressReporter,
    ) -> Result<(), InferenceEngineError> {
        let active_limit_bytes = loaded_model
            .runtime()
            .memory_limits()
            .active_memory_limit_bytes();
        let draft_load_result = SpeculativeDraftRuntime::load_for_model_with_node_budget_override(
            &mut loaded_model.model,
            active_limit_bytes,
            &self.core.model_directory,
            loaded_model.policy.draft_tree_node_budget_override,
            model_loading_performance_attribution,
        );
        let skip_reason = draft_load_skip_reason(&draft_load_result);
        let (draft_runtime, draft_status) = draft_runtime_and_status(draft_load_result);
        loaded_model.draft_load_skip_reason = skip_reason;
        loaded_model.draft_model_status = draft_status;
        if draft_runtime.is_some() && loaded_model.policy.use_two_tier_draft_shortlist {
            let uses_register_order = loaded_model
                .model
                .hybrid_kernels()
                .register_ordered_kernels
                .is_some();
            if let Err(shortlist_error) = B::install_draft_shortlist_vocabulary(
                &mut loaded_model.model,
                loaded_model.tokenizer_json_bytes.as_deref(),
                active_limit_bytes,
                uses_register_order,
            ) {
                tracing::warn!(
                    %shortlist_error,
                    family = B::FAMILY_LABEL,
                    "two-tier draft shortlist unavailable; scoring full target output head"
                );
            }
        }
        loaded_model.draft_runtime = draft_runtime;
        loaded_model.ensure_draft_policy();
        loaded_model
            .runtime()
            .synchronize_gpu_stream_and_clear_mlx_buffer_cache()
            .map_err(fatal_runtime_error)
    }

    fn adopt_loaded_model(&mut self, _model: &HybridLoadedModel<B>) {}

    fn engine_load_result(&self, minimum_mlx_memory_ceiling_bytes: u64) -> EngineLoadResult {
        let Some(loaded_model) = self.core.model.as_ref() else {
            return EngineLoadResult::new()
                .with_minimum_mlx_memory_ceiling_bytes(minimum_mlx_memory_ceiling_bytes);
        };
        let active_limit_bytes = u64::try_from(
            loaded_model
                .runtime()
                .memory_limits()
                .active_memory_limit_bytes(),
        )
        .unwrap_or(u64::MAX);
        EngineLoadResult::new()
            .with_expert_memory_mode(Some(loaded_model.expert_memory_mode()))
            .with_engine_placement(Some(B::engine_placement(
                &loaded_model.model,
                active_limit_bytes,
            )))
            .with_minimum_mlx_memory_ceiling_bytes(minimum_mlx_memory_ceiling_bytes)
            .with_draft_model_status(loaded_model.draft_model_status.clone())
            .with_prompt_processing_chunk_report(self.prompt_chunk_report)
            .with_parallel_slots_status(Some(self.core.parallel_slots_status()))
    }
}

impl<B: HybridServingBackend> TextMlxMemoryLimitHooks for HybridTextInferenceExecution<B> {
    fn change_model_mlx_memory_ceiling(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
        _request_is_running: bool,
    ) -> Result<(u64, MlxMemoryLimits), InferenceEngineError> {
        let loaded_model = self.core.model.as_mut().ok_or_else(|| {
            fatal_engine_error("MLX memory ceiling changed before a model loaded")
        })?;
        let outcome = B::resize_mlx_memory_ceiling(
            &mut loaded_model.model,
            requested_mlx_memory_ceiling_bytes,
            loaded_model.artifact_payload_bytes,
        )?;
        loaded_model.ensure_draft_policy();
        Ok(outcome)
    }
}
