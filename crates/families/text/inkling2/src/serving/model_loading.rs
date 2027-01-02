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
use text_generation::speculative::draft_model_status_report::{
    draft_load_skip_reason, draft_runtime_and_status,
};
use text_generation::speculative::engine_draft_runtime::SpeculativeDraftRuntime;

use super::memory_budget::ResidentMemoryBudget;
use crate::network::{ExpertPlacement, LanguageModel, PackTensors};
use crate::pack::PackDescription;

use super::draft_shortlist::Inkling2DraftVocabulary;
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
        let picture_tower =
            PictureTower::open(&tensors, description, validated_artifact.model_directory())
                .map_err(fatal_runtime_error)?;
        let prompt_chunk_tokens = self
            .core
            .prompt_processing_chunk_sizer
            .maximum_prompt_processing_chunk_size_tokens();
        let limit_bytes = runtime.memory_limits().active_memory_limit_bytes() as u64;
        let (model, memory_budget) = model_held_as_the_limit_allows(
            description,
            &tensors,
            picture_tower.as_ref(),
            prompt_chunk_tokens,
            limit_bytes,
        )?;
        drop(tensors);
        let loaded_model = Inkling2LoadedModel::new(
            runtime,
            model,
            picture_tower,
            memory_budget,
            self.core.full_attention_kv_state_growth_tokens,
        )?;
        loaded_model
            .materialize_weights()
            .map_err(fatal_runtime_error)?;
        Ok(loaded_model)
    }

    fn prepare_loaded_model(
        &mut self,
        model: &mut Inkling2LoadedModel,
        model_loading_performance_attribution: &mut PerformanceAttribution,
        _progress_reporter: &engine_core::inference_engine::LoadProgressReporter,
    ) -> Result<(), InferenceEngineError> {
        let active_memory_limit_bytes = TextServingModel::runtime(model)
            .memory_limits()
            .active_memory_limit_bytes();
        let draft_load_result = SpeculativeDraftRuntime::load_for_model(
            model,
            active_memory_limit_bytes,
            &self.core.model_directory,
            model_loading_performance_attribution,
        );
        let skip_reason = draft_load_skip_reason(&draft_load_result);
        let (draft_runtime, draft_status) = draft_runtime_and_status(draft_load_result);
        let draft_vocabulary = draft_runtime.as_ref().and_then(|loaded_drafter| {
            let scored_vocabulary_size =
                usize::try_from(model.language_model().description().scored_vocabulary_size)
                    .unwrap_or(0);
            let unseated_expert_bytes = model
                .memory_budget()
                .expert_bytes
                .saturating_sub(model.language_model().held_expert_bytes());
            match Inkling2DraftVocabulary::install_for_drafter(
                TextServingModel::runtime(model),
                model.language_model().vocabulary_projection(),
                scored_vocabulary_size,
                &self.core.model_directory,
                &loaded_drafter.drafter_directory,
                active_memory_limit_bytes,
                unseated_expert_bytes,
            ) {
                Ok(Some(vocab)) => {
                    tracing::info!(
                        shortlist_rows = vocab.token_count(),
                        shortlist_bytes = vocab.resident_bytes(),
                        "installed Inkling-2 two-tier DFlash2 draft shortlist"
                    );
                    Some(vocab)
                }
                Ok(None) => None,
                Err(shortlist_error) => {
                    tracing::warn!(
                        %shortlist_error,
                        "Inkling-2 two-tier draft shortlist unavailable; scoring full target output head"
                    );
                    None
                }
            }
        });
        model.install_draft_runtime(draft_runtime, draft_status, skip_reason);
        model.install_draft_vocabulary(draft_vocabulary);
        // Reading the weights leaves freed staging buffers in the
        // `mlx_buffer_cache`; the first request should start without them.
        TextServingModel::runtime(model)
            .synchronize_gpu_stream_and_clear_mlx_buffer_cache()
            .map_err(fatal_runtime_error)
    }

    fn adopt_loaded_model(&mut self, _model: &Inkling2LoadedModel) {}

    fn engine_load_result(&self, minimum_mlx_memory_ceiling_bytes: u64) -> EngineLoadResult {
        let (expert_memory_mode, draft_model_status, neural_engine_vision_status) =
            match self.core.model.as_ref() {
                Some(loaded) => (
                    Some(loaded.expert_memory_mode()),
                    loaded.draft_model_status().clone(),
                    loaded.neural_engine_vision_status(),
                ),
                None => (None, ipc_protocol::DraftModelStatus::None, None),
            };
        EngineLoadResult::new()
            .with_expert_memory_mode(expert_memory_mode)
            .with_minimum_mlx_memory_ceiling_bytes(minimum_mlx_memory_ceiling_bytes)
            .with_draft_model_status(draft_model_status)
            .with_neural_engine_vision_status(neural_engine_vision_status)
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

/// The language model with its experts where `limit_bytes` allows, and the
/// budget it is served under. Decided before any weight is read: a limit
/// that holds every weight keeps them all in memory; a smaller one reads
/// the experts from the SSD; one too small even for that is refused here,
/// which is kinder than failing inside the first prompt.
fn model_held_as_the_limit_allows(
    description: &PackDescription,
    tensors: &PackTensors<'_>,
    picture_tower: Option<&PictureTower>,
    prompt_chunk_tokens: usize,
    limit_bytes: u64,
) -> Result<(LanguageModel, ResidentMemoryBudget), InferenceEngineError> {
    let in_memory_model =
        LanguageModel::assemble(description.clone(), tensors, ExpertPlacement::InMemory)
            .map_err(fatal_runtime_error)?;
    let in_memory_budget =
        Inkling2LoadedModel::in_memory_budget(&in_memory_model, picture_tower, prompt_chunk_tokens);
    if in_memory_budget.admit_limit(limit_bytes).is_ok() {
        return Ok((in_memory_model, in_memory_budget));
    }
    let streaming_budget =
        in_memory_budget.streaming_experts(in_memory_model.largest_layer_expert_bytes());
    streaming_budget
        .admit_limit(limit_bytes)
        .map_err(|refusal| fatal_engine_error(refusal.to_string()))?;
    let held_expert_bytes = streaming_budget
        .held_expert_bytes_beside(streaming_budget.floor_bytes(), limit_bytes)
        .unwrap_or(0);
    let streaming_model = LanguageModel::assemble(
        description.clone(),
        tensors,
        ExpertPlacement::StreamedFromSsd { held_expert_bytes },
    )
    .map_err(fatal_runtime_error)?;
    Ok((streaming_model, streaming_budget))
}
