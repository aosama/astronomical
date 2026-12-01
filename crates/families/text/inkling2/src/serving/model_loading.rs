//! Loading the model on the owner thread, and holding it to a memory
//! limit it can serve under, at load and when the limit moves later.

use engine_core::astro_ssd_prompt_cache::quota_bounded_contract::resolve_quota_bounded_astro_ssd_prompt_cache_contract;
use engine_core::inference_engine::load_result::EngineLoadResult;
use engine_core::{
    AstroDecoderStateCacheLayout, AstroSsdPromptCacheModelContract,
    AstroSsdPromptCacheModelContractError, InferenceEngineError,
};
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use text_generation::engine_errors::{fatal_engine_error, fatal_runtime_error};
use text_generation::generation_loop::mlx_memory_limit_change::TextMlxMemoryLimitHooks;
use text_generation::generation_loop::model_loading_lifecycle::TextModelLoadingHooks;
use text_generation::generation_loop::model_loading_steps::AstroSsdPromptCacheContractResolver;
use text_generation::model::TextServingModel;
use text_generation::model::model_chunking_configuration::TextModelChunkingConfiguration;
use text_generation::model::text_model::TextModel;

use crate::network::{LanguageModel, PackTensors};

use super::engine::Inkling2InferenceExecution;
use super::loaded_model::Inkling2LoadedModel;
use super::pack_artifact::ValidatedInkling2Artifact;
use super::picture_tower::PictureTower;

impl TextModelLoadingHooks for Inkling2InferenceExecution {
    /// The pack's context reaches 1,048,576 tokens, and saving all of it
    /// would ask the SSD for tens of gigabytes; the saved context is halved
    /// until its blocks fit the quota, as for every model whose context
    /// outgrows it.
    const ASTRO_SSD_PROMPT_CACHE_CONTRACT_RESOLVER: AstroSsdPromptCacheContractResolver =
        quota_bounded_contract;

    fn load_and_materialize_model(
        &mut self,
        runtime: MlxRuntime,
        validated_artifact: ValidatedInkling2Artifact,
        _model_chunking: TextModelChunkingConfiguration,
        _model_loading_performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Inkling2LoadedModel, InferenceEngineError> {
        // The pack's files are opened once: the language model and the
        // vision tower take their tensors from the same lazy scope, and both
        // are built from the description the artifact already read.
        let description = validated_artifact.description();
        let tensors = PackTensors::open(&runtime, validated_artifact.model_directory())
            .map_err(fatal_runtime_error)?;
        let model =
            LanguageModel::assemble(description.clone(), &tensors).map_err(fatal_runtime_error)?;
        let picture_tower =
            PictureTower::open(&tensors, description, validated_artifact.model_directory())
                .map_err(fatal_runtime_error)?;
        drop(tensors);
        let prompt_chunk_tokens = self
            .core
            .prompt_processing_chunk_sizer
            .maximum_prompt_processing_chunk_size_tokens();
        let loaded_model = Inkling2LoadedModel::new(
            runtime,
            model,
            picture_tower,
            prompt_chunk_tokens,
            self.core.full_attention_kv_state_growth_tokens,
        )?;
        // Checked before any weight is read: saying so now is kinder than
        // failing inside the first prompt.
        let limit_bytes = loaded_model
            .runtime()
            .memory_limits()
            .active_memory_limit_bytes() as u64;
        loaded_model
            .memory_budget()
            .admit_limit(limit_bytes)
            .map_err(|refusal| fatal_engine_error(refusal.to_string()))?;
        loaded_model
            .materialize_weights()
            .map_err(fatal_runtime_error)?;
        Ok(loaded_model)
    }

    fn prepare_loaded_model(
        &mut self,
        model: &mut Inkling2LoadedModel,
        _model_loading_performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), InferenceEngineError> {
        // Reading the weights leaves freed staging buffers in the
        // `mlx_buffer_cache`; the first request should start without them.
        model
            .runtime()
            .synchronize_gpu_stream_and_clear_mlx_buffer_cache()
            .map_err(fatal_runtime_error)
    }

    fn adopt_loaded_model(&mut self, _model: &Inkling2LoadedModel) {}

    fn engine_load_result(&self, minimum_mlx_memory_ceiling_bytes: u64) -> EngineLoadResult {
        let expert_memory_mode = self
            .core
            .model
            .as_ref()
            .map(Inkling2LoadedModel::expert_memory_mode);
        EngineLoadResult::new()
            .with_expert_memory_mode(expert_memory_mode)
            .with_minimum_mlx_memory_ceiling_bytes(minimum_mlx_memory_ceiling_bytes)
    }
}

impl TextMlxMemoryLimitHooks for Inkling2InferenceExecution {
    /// The limit may move anywhere at or above the budget's floor. A
    /// smaller request is refused with the least this model serves under.
    fn change_model_mlx_memory_ceiling(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
        _request_is_running: bool,
    ) -> Result<(u64, MlxMemoryLimits), InferenceEngineError> {
        let model =
            self.core.model.as_mut().ok_or_else(|| {
                fatal_engine_error("the memory limit changed before a model loaded")
            })?;
        let memory_limits = model.move_memory_limit(requested_mlx_memory_ceiling_bytes)?;
        Ok((model.memory_budget().floor_bytes(), memory_limits))
    }
}

/// engine-core's quota-bounded resolution in the shape the loop's resolver
/// takes; the argument list is the loop's.
#[allow(clippy::too_many_arguments)]
fn quota_bounded_contract(
    model_id: String,
    model_revision: String,
    persistence_layout: AstroDecoderStateCacheLayout,
    maximum_context_token_count: usize,
    active_memory_limit_bytes: u64,
    global_quota_bytes: u64,
    configured_block_token_count: Option<usize>,
    common_prefix_stride_blocks: u32,
) -> Result<AstroSsdPromptCacheModelContract, AstroSsdPromptCacheModelContractError> {
    resolve_quota_bounded_astro_ssd_prompt_cache_contract(
        &model_id,
        &model_revision,
        persistence_layout,
        maximum_context_token_count,
        active_memory_limit_bytes,
        global_quota_bytes,
        configured_block_token_count,
        common_prefix_stride_blocks,
    )
}
