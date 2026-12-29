//! The state every text engine keep between engine steps.
//!
//! The engines hold the same 23 fields under the same names and build them
//! the same way from a validated artifact, so they share one
//! [`TextExecutionCore`] and each engine adds only the fields of its own
//! features (the Neural Engine prefill and the decode `astro_expert_cache`
//! policy for the Qwen3.5 text engine). Steps that read
//! only this state live here once.

use std::path::PathBuf;
use std::sync::Arc;

use ipc_protocol::{ParallelSlotsStatus, RequestId, WorkerChunkingConfiguration, WorkerEvent};
use memory_policy::parallel_slots::{MAXIMUM_PARALLEL_SLOTS, MINIMUM_PARALLEL_SLOTS};
use runtime_integration::MlxMemoryLimits;

use crate::engine_errors::{fatal_engine_error, fatal_runtime_error};
use crate::engine_request::TextEngineRequest;
use crate::model::TextServingModel;
use crate::{
    AstroSsdPromptCacheDiskStore, AstroSsdPromptCacheDiskStoreConfig,
    AstroSsdPromptCacheModelContract, InferenceEngineError, PerformanceAttribution,
    PerformanceAttributionLog, PersistentVisualEmbeddingModelContract,
    build_astro_ssd_prompt_cache_stats_event,
};
use engine_core::astro_ssd_prompt_cache::AstroSsdPromptCachePublicationQueue;
use engine_core::astro_ssd_prompt_cache::counters::AstroSsdPromptCacheCounters;

use crate::generation_loop::generation_request_validation::TextGenerationRequestLimits;
use crate::generation_loop::prompt_processing_chunk_sizer::PromptProcessingChunkSizer;
use crate::generation_loop::serving_artifact::TextServingArtifact;

pub struct TextExecutionCore<Model, RequestExtension, Artifact> {
    pub active_requests: Vec<TextEngineRequest<RequestExtension>>,
    /// Memory-governed concurrent slot capacity (`1..=8`, #3093).
    pub admitted_parallel_slots: u8,
    /// Optional explicit `runtime.parallel_slots` setting (`None` = automatic).
    pub requested_parallel_slots: Option<u8>,
    /// Exact reason when `admitted_parallel_slots` was clamped below target.
    pub parallel_slots_clamp_reason: Option<String>,
    pub model: Option<Model>,
    pub validated_artifact: Option<Artifact>,
    /// Directory containing the safetensors model shards.
    pub model_directory: PathBuf,
    pub model_id: Option<String>,
    pub model_revision: Option<String>,
    pub end_of_sequence_token_ids: Vec<u32>,
    /// Token ID that closes the thinking block. Used to enforce thinking_budget.
    pub think_end_token_id: u32,
    pub vocabulary_size: u32,
    /// The configured context limit; advisory, and advertised unchanged.
    pub maximum_position_count: usize,
    /// Model artifact's native position range: the only hard rejection
    /// boundary for request context.
    pub hard_maximum_position_count: usize,
    pub context_memory_reservation_bytes_per_token: usize,
    /// Capacity-growth granularity for full-attention KV slabs.
    pub full_attention_kv_state_growth_tokens: i32,
    pub memory_limits: MlxMemoryLimits,
    pub prompt_processing_chunk_sizer: PromptProcessingChunkSizer,
    pub chunking: WorkerChunkingConfiguration,
    pub model_loading_performance_attribution: Option<PerformanceAttribution>,
    pub performance_attribution_log: PerformanceAttributionLog,
    pub astro_ssd_prompt_cache: Option<Arc<AstroSsdPromptCacheDiskStore>>,
    /// The background writer for `astro_ssd_prompt_cache` blocks; dropping it
    /// (a model unload or reload) writes what is still queued first.
    pub astro_ssd_prompt_cache_publication_queue: Option<AstroSsdPromptCachePublicationQueue>,
    pub astro_ssd_prompt_cache_disk_store_config: Option<AstroSsdPromptCacheDiskStoreConfig>,
    pub astro_ssd_prompt_cache_counters: AstroSsdPromptCacheCounters,
    pub astro_ssd_prompt_cache_model_contract: Option<AstroSsdPromptCacheModelContract>,
    pub persistent_visual_embedding_model_contract: Option<PersistentVisualEmbeddingModelContract>,
    pub retained_live_turn_sessions: crate::decoder_state::RetainedLiveTurnSessionPool,
}

/// An engine that keeps a [`TextExecutionCore`], so code shared by both
/// engines can reach the core of either.
pub trait TextExecutionCoreOwner {
    type Model: TextServingModel;
    type RequestExtension;
    /// The validated artifact the engine loads its model from.
    type Artifact: TextServingArtifact;

    fn execution_core(
        &self,
    ) -> &TextExecutionCore<Self::Model, Self::RequestExtension, Self::Artifact>;

    fn execution_core_mut(
        &mut self,
    ) -> &mut TextExecutionCore<Self::Model, Self::RequestExtension, Self::Artifact>;
}

/// What the worker resolves before an engine starts.
pub struct TextExecutionCoreSettings<Artifact> {
    pub validated_artifact: Artifact,
    pub active_memory_limit_bytes: usize,
    pub mlx_buffer_cache_limit_bytes: usize,
    pub astro_ssd_prompt_cache_disk_store_config: Option<AstroSsdPromptCacheDiskStoreConfig>,
    pub prompt_processing_chunk_sizer: PromptProcessingChunkSizer,
    pub think_end_token_id: u32,
    pub model_directory: PathBuf,
    pub maximum_context_tokens: u32,
    pub chunking: WorkerChunkingConfiguration,
    pub model_loading_performance_attribution: PerformanceAttribution,
    pub performance_attribution_log: PerformanceAttributionLog,
}

impl<Artifact: TextServingArtifact> TextExecutionCoreSettings<Artifact> {
    /// Derives the engine limits from the artifact, refusing a configured
    /// context that is zero or larger than the artifact allows. Runs before
    /// the MLX owner thread starts, so a bad setting fails the engine's
    /// construction instead of its first request.
    pub fn validate(
        self,
    ) -> Result<TextValidatedExecutionCoreSettings<Artifact>, InferenceEngineError> {
        let full_attention_kv_state_growth_tokens = checked_full_attention_growth_tokens(
            self.chunking.full_attention_key_value_growth_tokens,
        )?;
        let artifact_maximum_position_count = self.validated_artifact.maximum_position_count();
        check_configured_context(self.maximum_context_tokens, artifact_maximum_position_count)?;
        let context_memory_reservation_bytes_per_token = self
            .validated_artifact
            .context_memory_reservation_bytes(1)
            .ok_or_else(|| fatal_engine_error("context memory reservation overflowed"))?;
        let memory_limits = MlxMemoryLimits::new(
            self.active_memory_limit_bytes,
            self.mlx_buffer_cache_limit_bytes,
        )
        .map_err(fatal_runtime_error)?;
        Ok(TextValidatedExecutionCoreSettings {
            hard_maximum_position_count: artifact_maximum_position_count as usize,
            context_memory_reservation_bytes_per_token,
            full_attention_kv_state_growth_tokens,
            memory_limits,
            settings: self,
        })
    }
}

/// The full-attention KV growth step as MLX takes it, an `i32`.
pub fn checked_full_attention_growth_tokens(
    full_attention_key_value_growth_tokens: u32,
) -> Result<i32, InferenceEngineError> {
    i32::try_from(full_attention_key_value_growth_tokens)
        .map_err(|_| fatal_engine_error("full-attention growth tokens exceed Int32 range"))
}

/// The configured context must be positive and no larger than the artifact's
/// own position range, which is the only hard limit a request is held to.
pub fn check_configured_context(
    maximum_context_tokens: u32,
    artifact_maximum_position_count: u32,
) -> Result<(), InferenceEngineError> {
    if maximum_context_tokens == 0 || maximum_context_tokens > artifact_maximum_position_count {
        return Err(fatal_engine_error(
            "effective context must be positive and not exceed the artifact context",
        ));
    }
    Ok(())
}

/// Settings that passed [`TextExecutionCoreSettings::validate`], with the
/// limits derived from them. They hold no MLX handle, so they can move onto
/// the MLX owner thread, where the core is built.
pub struct TextValidatedExecutionCoreSettings<Artifact> {
    settings: TextExecutionCoreSettings<Artifact>,
    hard_maximum_position_count: usize,
    context_memory_reservation_bytes_per_token: usize,
    full_attention_kv_state_growth_tokens: i32,
    memory_limits: MlxMemoryLimits,
}

impl<Model, RequestExtension, Artifact: TextServingArtifact>
    TextExecutionCore<Model, RequestExtension, Artifact>
{
    /// Builds the core on the MLX owner thread, with no model loaded yet.
    pub fn new(validated_settings: TextValidatedExecutionCoreSettings<Artifact>) -> Self {
        let TextValidatedExecutionCoreSettings {
            settings,
            hard_maximum_position_count,
            context_memory_reservation_bytes_per_token,
            full_attention_kv_state_growth_tokens,
            memory_limits,
        } = validated_settings;
        Self {
            active_requests: Vec::new(),
            admitted_parallel_slots: MINIMUM_PARALLEL_SLOTS,
            requested_parallel_slots: None,
            parallel_slots_clamp_reason: None,
            model: None,
            end_of_sequence_token_ids: settings
                .validated_artifact
                .end_of_sequence_token_ids()
                .to_vec(),
            think_end_token_id: settings.think_end_token_id,
            vocabulary_size: settings.validated_artifact.vocabulary_size(),
            maximum_position_count: settings.maximum_context_tokens as usize,
            hard_maximum_position_count,
            context_memory_reservation_bytes_per_token,
            full_attention_kv_state_growth_tokens,
            memory_limits,
            validated_artifact: Some(settings.validated_artifact),
            model_directory: settings.model_directory,
            model_id: None,
            model_revision: None,
            prompt_processing_chunk_sizer: settings.prompt_processing_chunk_sizer,
            chunking: settings.chunking,
            model_loading_performance_attribution: Some(
                settings.model_loading_performance_attribution,
            ),
            performance_attribution_log: settings.performance_attribution_log,
            astro_ssd_prompt_cache: None,
            astro_ssd_prompt_cache_publication_queue: None,
            astro_ssd_prompt_cache_disk_store_config: settings
                .astro_ssd_prompt_cache_disk_store_config,
            astro_ssd_prompt_cache_counters: AstroSsdPromptCacheCounters::default(),
            astro_ssd_prompt_cache_model_contract: None,
            persistent_visual_embedding_model_contract: None,
            retained_live_turn_sessions: crate::decoder_state::RetainedLiveTurnSessionPool::new(
                usize::from(MINIMUM_PARALLEL_SLOTS),
            ),
        }
    }

    #[must_use]
    pub fn has_active_requests(&self) -> bool {
        !self.active_requests.is_empty()
    }

    #[must_use]
    pub fn active_request_count(&self) -> usize {
        self.active_requests.len()
    }

    #[must_use]
    pub fn can_admit_another_request(&self) -> bool {
        self.active_requests.len()
            < usize::from(self.admitted_parallel_slots.max(MINIMUM_PARALLEL_SLOTS))
    }

    pub fn insert_active_request(&mut self, request: TextEngineRequest<RequestExtension>) {
        self.active_requests.push(request);
    }

    pub fn take_active_request(
        &mut self,
        request_id: RequestId,
    ) -> Option<TextEngineRequest<RequestExtension>> {
        let slot_index = self
            .active_requests
            .iter()
            .position(|request| request.request_id == request_id)?;
        Some(self.active_requests.remove(slot_index))
    }

    #[must_use]
    pub fn active_request_ref(
        &self,
        request_id: RequestId,
    ) -> Option<&TextEngineRequest<RequestExtension>> {
        self.active_requests
            .iter()
            .find(|request| request.request_id == request_id)
    }

    pub fn active_request_mut(
        &mut self,
        request_id: RequestId,
    ) -> Option<&mut TextEngineRequest<RequestExtension>> {
        self.active_requests
            .iter_mut()
            .find(|request| request.request_id == request_id)
    }

    /// Updates admitted slot capacity (`1..=8`) and resizes the retained
    /// live-turn session pool accordingly. Returns `true` if any retained
    /// session was evicted during down-sizing.
    pub fn set_parallel_slot_budget(
        &mut self,
        admitted_slots: u8,
        requested_slots: Option<u8>,
        clamp_reason: Option<String>,
    ) -> bool {
        let clamped_slots = admitted_slots.clamp(MINIMUM_PARALLEL_SLOTS, MAXIMUM_PARALLEL_SLOTS);
        self.admitted_parallel_slots = clamped_slots;
        self.requested_parallel_slots = requested_slots;
        self.parallel_slots_clamp_reason = clamp_reason;
        self.retained_live_turn_sessions
            .set_capacity(usize::from(clamped_slots))
    }

    /// Total `astro_decoder_state_cache` payload bytes currently held across
    /// all active requests plus idle retained live turn sessions.
    #[must_use]
    pub fn total_context_payload_bytes(&self) -> u64 {
        let active_bytes: u64 = self
            .active_requests
            .iter()
            .map(|request| request.request_decoder_state.payload_byte_count())
            .fold(0_u64, u64::saturating_add);
        active_bytes.saturating_add(
            self.retained_live_turn_sessions
                .total_retained_payload_bytes(),
        )
    }

    /// Total MLX payload bytes held by live visual embedding arrays across
    /// active requests whose prompt prefill has not yet consumed all rows.
    #[must_use]
    pub fn total_visual_embeddings_payload_bytes(&self) -> u64 {
        self.active_requests
            .iter()
            .filter_map(|request| request.visual_embeddings.as_ref())
            .map(|visual_embeddings| {
                u64::try_from(visual_embeddings.byte_count()).unwrap_or(u64::MAX)
            })
            .fold(0_u64, u64::saturating_add)
    }

    /// Snapshot of current slot admission, live active slot phases, and
    /// protected slot-0 status for `/v1/status` and Observatory (#3093).
    #[must_use]
    pub fn parallel_slots_status(&self) -> ParallelSlotsStatus {
        let prefilling_count = self
            .active_requests
            .iter()
            .filter(|request| {
                request.prefill_cursor < request.input_token_ids.len().saturating_sub(1)
            })
            .count();
        let active_count = self.active_requests.len();
        let decoding_count = active_count.saturating_sub(prefilling_count);
        ParallelSlotsStatus {
            admitted_slots: self.admitted_parallel_slots,
            requested_slots: self.requested_parallel_slots,
            active_slots: u8::try_from(active_count).unwrap_or(u8::MAX),
            decoding_slots: u8::try_from(decoding_count).unwrap_or(u8::MAX),
            prefilling_slots: u8::try_from(prefilling_count).unwrap_or(u8::MAX),
            retained_session_count: u8::try_from(self.retained_live_turn_sessions.retained_count())
                .unwrap_or(u8::MAX),
            protected_slot_zero_tokens: self
                .retained_live_turn_sessions
                .protected_slot_zero_tokens(),
            clamp_reason: self.parallel_slots_clamp_reason.clone(),
        }
    }

    /// The loaded model; an engine asked to serve without one has lost it,
    /// which is fatal.
    pub fn loaded_model(&self) -> Result<&Model, InferenceEngineError> {
        self.model
            .as_ref()
            .ok_or_else(|| fatal_engine_error("engine lost its loaded model"))
    }

    /// The visual embedding contract of the loaded model, present once a
    /// model is loaded.
    pub fn loaded_persistent_visual_embedding_model_contract(
        &self,
    ) -> Result<&crate::PersistentVisualEmbeddingModelContract, InferenceEngineError> {
        self.persistent_visual_embedding_model_contract
            .as_ref()
            .ok_or_else(|| {
                fatal_engine_error("persistent visual embedding model contract is not loaded")
            })
    }

    /// The attribution recorded while the engine was built, taken once by the
    /// model load that finishes it; disabled when it was already taken.
    pub fn take_model_loading_performance_attribution(&mut self) -> PerformanceAttribution {
        self.model_loading_performance_attribution
            .take()
            .unwrap_or_else(PerformanceAttribution::disabled)
    }

    /// The loaded model's limits a new request is checked against.
    pub fn generation_request_limits(&self) -> TextGenerationRequestLimits {
        TextGenerationRequestLimits {
            is_model_loaded: self.model.is_some(),
            think_end_token_id: self.think_end_token_id,
            vocabulary_size: self.vocabulary_size,
            maximum_position_count: self.maximum_position_count,
            hard_maximum_position_count: self.hard_maximum_position_count,
        }
    }

    /// The `astro_ssd_prompt_cache` statistics event, when one is open.
    pub fn astro_ssd_prompt_cache_stats_event(&self) -> Option<WorkerEvent> {
        let astro_ssd_prompt_cache = self.astro_ssd_prompt_cache.as_ref()?;
        let disk_store_config = self.astro_ssd_prompt_cache_disk_store_config.as_ref()?;
        Some(build_astro_ssd_prompt_cache_stats_event(
            &self.astro_ssd_prompt_cache_counters,
            u64::try_from(
                astro_ssd_prompt_cache
                    .model_contract_ref()
                    .block_token_count(),
            )
            .unwrap_or(u64::MAX),
            u64::try_from(astro_ssd_prompt_cache.sequence_state_block_count()).unwrap_or(u64::MAX),
            u64::try_from(astro_ssd_prompt_cache.boundary_state_snapshot_count())
                .unwrap_or(u64::MAX),
            u64::try_from(astro_ssd_prompt_cache.visual_embedding_count()).unwrap_or(u64::MAX),
            astro_ssd_prompt_cache.total_size_bytes(),
            astro_ssd_prompt_cache.visual_embedding_total_size_bytes(),
            disk_store_config.global_astro_ssd_prompt_cache_maximum_size_bytes(),
        ))
    }

    /// Clears this model's blocks, or every model's, from the
    /// `astro_ssd_prompt_cache`; `None` when none is open. Drops any retained
    /// live turn session targeting the cleared namespace.
    pub fn clear_astro_ssd_prompt_cache(
        &mut self,
        model_id: Option<&str>,
        clear_scope: ipc_protocol::AstroSsdPromptCacheClearScope,
    ) -> Result<Option<WorkerEvent>, InferenceEngineError> {
        let should_drop_retained = model_id.is_none() || model_id == self.model_id.as_deref();
        if should_drop_retained {
            self.retained_live_turn_sessions.clear();
        }
        let Some(astro_ssd_prompt_cache) = self.astro_ssd_prompt_cache.as_ref() else {
            return Ok(None);
        };
        let clear_outcome = astro_ssd_prompt_cache
            .clear_astro_ssd_prompt_cache_with_scope(model_id, clear_scope)
            .map_err(|clear_error| fatal_engine_error(clear_error.to_string()))?;
        Ok(Some(WorkerEvent::AstroSsdPromptCacheCleared {
            model_id: clear_outcome.model_id,
            blocks_removed: clear_outcome.blocks_removed,
            bytes_freed: clear_outcome.bytes_freed,
        }))
    }

    /// Runs a minimal 1-element GPU operation when a model is loaded and no
    /// request is active, keeping Apple Silicon AGX clocks and the Metal
    /// command queue warm across brief interactive pauses between replies.
    pub fn pulse_agx_residency(&self)
    where
        Model: TextServingModel,
    {
        if self.has_active_requests() {
            return;
        }
        let Some(model) = self.model.as_ref() else {
            return;
        };
        let Ok(zero_scalar) = mlx_bridge::MlxArray::from_f32(&[0.0], &[1]) else {
            return;
        };
        let runtime = model.runtime();
        let Ok(touched) = runtime.add(&zero_scalar, &zero_scalar) else {
            return;
        };
        let _ = runtime.evaluate_arrays(&[&touched]);
    }
}

#[cfg(test)]
#[path = "execution_core_tests.rs"]
mod execution_core_tests;
