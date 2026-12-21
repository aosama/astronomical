use crate::serving::serving_session_snapshot::ServingSessionSnapshot;
use ipc_protocol::{
    DaemonWorkerStatus, ExpertLayerSeatingCounts, ExpertMemoryMode, WorkerEvent,
    WorkerExpertResidencySnapshot, WorkerMlxMemorySnapshot, WorkerModelCapabilities,
    WorkerPromptProcessingPhase, WorkerRuntimeFeatureConfiguration,
};
use tokio::time::Instant;

mod publisher;

#[cfg(test)]
#[path = "health/custom_metal_kernels_tests.rs"]
mod custom_metal_kernels_tests;
#[cfg(test)]
#[path = "health/expert_streaming_tests.rs"]
mod expert_streaming_tests;
#[cfg(test)]
#[path = "health/health_test_support.rs"]
mod health_test_support;
#[cfg(test)]
#[path = "health/model_load_in_flight_tests.rs"]
mod model_load_in_flight_tests;
#[cfg(test)]
mod neural_engine_prefill_tests;
#[cfg(test)]
#[path = "health/prompt_processing_chunk_tests.rs"]
mod prompt_processing_chunk_tests;
#[cfg(test)]
mod reply_drafting_tests;
#[cfg(test)]
#[path = "health/reply_generation_speed_tests.rs"]
mod reply_generation_speed_tests;
#[cfg(test)]
#[path = "health/reply_peak_memory_tests.rs"]
mod reply_peak_memory_tests;
#[cfg(test)]
#[path = "health/request_progress_count_tests.rs"]
mod request_progress_count_tests;

pub(crate) mod expert_streaming;

pub(crate) use publisher::{
    clear_active_request_progress, clear_latest_mlx_memory_snapshot,
    publish_active_request_progress, publish_activity, publish_astro_ssd_prompt_cache_stats,
    publish_custom_metal_kernels, publish_draft_model, publish_engine_status_event,
    publish_expert_memory_mode, publish_expert_residency, publish_expert_streaming_stats,
    publish_health, publish_latest_mlx_memory_snapshot, publish_mlx_memory_limit_changed,
    publish_mlx_memory_limit_rejection, publish_model_load_in_flight,
    publish_neural_engine_prefill, publish_pending_astro_ssd_prompt_cache_clear,
    publish_prompt_processing_chunk, publish_worker_expert_residency, record_neural_engine_chunk,
    record_prompt_work_reuse, record_reply_drafting, record_reply_peak_mlx_memory,
    record_running_generation, record_running_prefill, record_serving_session,
};

/// Coarse worker availability state exposed by the daemon readiness endpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkerHealthStatus {
    /// The worker process is responsive but its inference engine is still loading.
    Loading,
    /// The worker is available for new requests.
    Ready,
    /// The worker is being replaced so a loaded model can be freed. No model
    /// is resident, and a request that arrives waits for the empty worker.
    Unloading,
    /// The worker is absent or otherwise unavailable.
    Unavailable,
}

impl From<WorkerHealthStatus> for DaemonWorkerStatus {
    fn from(worker_health_status: WorkerHealthStatus) -> Self {
        match worker_health_status {
            WorkerHealthStatus::Loading => Self::Loading,
            WorkerHealthStatus::Ready => Self::Ready,
            WorkerHealthStatus::Unloading => Self::Unloading,
            WorkerHealthStatus::Unavailable => Self::Unavailable,
        }
    }
}

impl WorkerHealthStatus {
    /// Stable text used by readiness responses and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Loading => "loading",
            Self::Ready => "ready",
            Self::Unloading => "unloading",
            Self::Unavailable => "unavailable",
        }
    }

    /// Whether the worker should currently receive new requests.
    #[must_use]
    pub const fn is_ready(self) -> bool {
        matches!(self, Self::Ready)
    }

    /// Whether a request that arrives now should wait for this worker instead
    /// of being refused. Worker start and model unload both replace the
    /// worker; an unavailable worker is not coming back on its own.
    #[must_use]
    pub const fn is_transitioning(self) -> bool {
        matches!(self, Self::Loading | Self::Unloading)
    }
}

/// Current activity of the one local worker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkerActivity {
    /// No generation request is active.
    Idle,
    /// A request is active but no output has reached the daemon yet.
    PromptProcessing,
    /// Prompt processing finished and expert ownership is being prepared for decode.
    GenerationPreparation,
    /// At least one generated output has reached the daemon.
    Generating,
    /// Native image conditioning, denoising, decoding, or encoding is active.
    ImageGeneration,
    /// A speech model is reading text aloud.
    Speaking,
    /// A speech recognition model is transcribing audio to text.
    Transcribing,
}

impl WorkerActivity {
    /// Stable text used by the status endpoint and menu bar display.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        config::exhaustive_table!(self, {
            Self::Idle => "idle",
            Self::PromptProcessing => "prompt_processing",
            Self::GenerationPreparation => "generation_preparation",
            Self::Generating => "generating",
            Self::ImageGeneration => "image_generation",
            Self::Speaking => "speaking",
            Self::Transcribing => "transcribing",
        })
    }
}

/// The residency counts a preparation announcement carried, as the status
/// reports them under its progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparationResidencyCounts {
    pub total_layer_count: u32,
    pub resident_expert_count: u32,
    pub resident_expert_payload_bytes: u64,
}

impl From<ExpertResidencySnapshot> for PreparationResidencyCounts {
    fn from(expert_residency: ExpertResidencySnapshot) -> Self {
        Self {
            total_layer_count: expert_residency.total_layer_count,
            resident_expert_count: expert_residency.resident_expert_count,
            resident_expert_payload_bytes: expert_residency.resident_expert_payload_bytes,
        }
    }
}

/// Per-request progress snapshot copied directly from one worker progress event.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ActiveRequestProgress {
    /// Accumulated prompt-processing progress for the active request.
    Prefill {
        prompt_processing_phase: WorkerPromptProcessingPhase,
        processed_tokens: u32,
        total_tokens: u32,
        /// Daemon wall-clock origin used only for live status presentation.
        request_started_at: Instant,
        elapsed_millis: u64,
        /// Present only after the engine completes and measures a prefill chunk.
        completed_prefill_chunk_tokens: Option<u32>,
        /// Present while the prompt is read one layer at a time: no token
        /// is finished until the last layer, so progress is in layers.
        prompt_layer_progress: Option<ipc_protocol::WorkerPromptLayerProgress>,
    },
    /// Prefill completed and the worker is preparing the first decode forward.
    GenerationPreparation {
        request_started_at: Instant,
        preparation_started_at: Instant,
        /// The residency counts the engine announced with preparation, or
        /// `None` when it announces before reconciling decode residency.
        preparation_residency_counts: Option<PreparationResidencyCounts>,
    },
    /// Accumulated generation progress for the active request.
    Generation {
        generated_token_count: u32,
        maximum_output_tokens: u32,
        elapsed_millis: u64,
    },
    /// Current phase and denoising progress for one image request.
    ImageGeneration {
        phase: ipc_protocol::ImageGenerationPhase,
        completed_steps: u16,
        total_steps: u16,
        elapsed_millis: u64,
    },
}

/// Latest worker-reported retained-expert topology.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpertResidencySnapshot {
    pub total_layer_count: u32,
    pub resident_expert_count: u32,
    pub resident_expert_payload_bytes: u64,
    pub complete_expert_payload_byte_count: u64,
    pub expert_capacity: u32,
    pub layer_seating: ExpertLayerSeatingCounts,
    /// A dense model's kept and streamed decoder layers (issue #1985).
    pub dense_layers: Option<ipc_protocol::WorkerDenseLayerResidency>,
}

impl From<WorkerExpertResidencySnapshot> for ExpertResidencySnapshot {
    fn from(expert_residency: WorkerExpertResidencySnapshot) -> Self {
        Self {
            total_layer_count: expert_residency.total_layer_count,
            resident_expert_count: expert_residency.resident_expert_count,
            resident_expert_payload_bytes: expert_residency.resident_expert_payload_bytes,
            complete_expert_payload_byte_count: expert_residency.complete_expert_payload_byte_count,
            expert_capacity: expert_residency.expert_capacity,
            layer_seating: expert_residency.layer_seating,
            dense_layers: expert_residency.dense_layers,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AstroSsdPromptCacheSummary {
    pub hits: u64,
    pub misses: u64,
    pub tokens_saved: u64,
    pub block_token_count: u64,
    pub sequence_state_block_count: u64,
    pub boundary_state_snapshot_count: u64,
    pub visual_embedding_count: u64,
    pub total_size_bytes: u64,
    pub visual_embedding_total_size_bytes: u64,
    pub maximum_size_bytes: u64,
    pub visual_embedding_hits: u64,
    pub visual_embedding_misses: u64,
    pub visual_embedding_rows_loaded: u64,
    pub partial_tail_hits: u64,
}

/// Scope of the newest astro SSD prompt cache clear waiting for generation to become idle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PendingAstroSsdPromptCacheClear {
    pub model_id: Option<String>,
}

impl AstroSsdPromptCacheSummary {
    pub fn from_worker_event(astro_ssd_prompt_cache_stats: Option<&WorkerEvent>) -> Self {
        let Some(WorkerEvent::AstroSsdPromptCacheStats {
            astro_ssd_prompt_cache_hits,
            astro_ssd_prompt_cache_misses,
            astro_ssd_prompt_cache_tokens_saved,
            astro_ssd_prompt_cache_block_token_count,
            astro_ssd_prompt_cache_sequence_state_block_count,
            astro_ssd_prompt_cache_boundary_state_snapshot_count,
            astro_ssd_prompt_cache_visual_embedding_count,
            astro_ssd_prompt_cache_total_size_bytes,
            astro_ssd_prompt_cache_visual_embedding_total_size_bytes,
            astro_ssd_prompt_cache_maximum_size_bytes,
            astro_ssd_prompt_cache_visual_embedding_hits,
            astro_ssd_prompt_cache_visual_embedding_misses,
            astro_ssd_prompt_cache_visual_embedding_rows_loaded,
            astro_ssd_prompt_cache_partial_tail_hits,
        }) = astro_ssd_prompt_cache_stats
        else {
            return Self::default();
        };
        Self {
            hits: *astro_ssd_prompt_cache_hits,
            misses: *astro_ssd_prompt_cache_misses,
            tokens_saved: *astro_ssd_prompt_cache_tokens_saved,
            block_token_count: *astro_ssd_prompt_cache_block_token_count,
            sequence_state_block_count: *astro_ssd_prompt_cache_sequence_state_block_count,
            boundary_state_snapshot_count: *astro_ssd_prompt_cache_boundary_state_snapshot_count,
            visual_embedding_count: *astro_ssd_prompt_cache_visual_embedding_count,
            total_size_bytes: *astro_ssd_prompt_cache_total_size_bytes,
            visual_embedding_total_size_bytes:
                *astro_ssd_prompt_cache_visual_embedding_total_size_bytes,
            maximum_size_bytes: *astro_ssd_prompt_cache_maximum_size_bytes,
            visual_embedding_hits: *astro_ssd_prompt_cache_visual_embedding_hits,
            visual_embedding_misses: *astro_ssd_prompt_cache_visual_embedding_misses,
            visual_embedding_rows_loaded: *astro_ssd_prompt_cache_visual_embedding_rows_loaded,
            partial_tail_hits: *astro_ssd_prompt_cache_partial_tail_hits,
        }
    }

    pub fn hit_rate(self) -> f64 {
        let query_count = self.hits.saturating_add(self.misses);
        if query_count == 0 {
            return 0.0;
        }
        let hit_rate = self.hits as f64 / query_count as f64;
        (hit_rate * 10_000.0).round() / 10_000.0
    }
}

/// Snapshot of the daemon's current worker health assessment.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkerHealthSnapshot {
    /// Coarse worker availability state.
    pub status: WorkerHealthStatus,
    /// Fine-grained activity while the worker remains ready.
    pub activity: WorkerActivity,
    /// Exact worker-reported model identity when the worker is ready.
    pub ready_model_id: Option<String>,
    /// The model being freed while the worker is replaced to unload it.
    /// Set only while `status` is `Unloading`, and only when that model was known.
    pub unloading_model_id: Option<String>,
    /// Worker-reported typed model capabilities when the worker is ready.
    pub ready_model_capabilities: Option<WorkerModelCapabilities>,
    /// Optional per-request progress for the currently active generation.
    pub active_request_progress: Option<ActiveRequestProgress>,
    /// Latest worker-reported sparse-expert residency.
    pub expert_memory_mode: Option<ExpertMemoryMode>,
    /// What the loaded model's opt-in Neural Engine prefill is doing; `None`
    /// when the setting is off or no model is loaded.
    pub neural_engine_prefill: Option<ipc_protocol::NeuralEnginePrefillStatus>,
    /// Whether the loaded model drafts with a DFlash draft model; `None` when
    /// no model is loaded or its engine never looks for one.
    pub draft_model: Option<ipc_protocol::DraftModelStatus>,
    /// What the capability probes proved about Astronomical's own Metal
    /// kernels and which of them the loaded model holds; `None` when no model
    /// is loaded or its engine has no custom kernels.
    pub custom_metal_kernels: Option<ipc_protocol::CustomMetalKernelReport>,
    /// The prompt chunk the loaded model reads prompts in and what decided
    /// it; `None` when no model is loaded or its engine settles no chunk.
    pub prompt_processing_chunk: Option<ipc_protocol::PromptProcessingChunkReport>,
    /// What drafting did for the last finished reply; `None` when it did not draft.
    pub last_reply_drafting: Option<ipc_protocol::RequestDraftingStatistics>,
    /// Drafting summed over every reply since this model loaded.
    pub session_drafting: ipc_protocol::RequestDraftingStatistics,
    /// The most MLX memory in use at any moment of the last finished reply,
    /// prompt reading included; `None` before a reply finishes or when the
    /// engine sent no memory reading during it.
    pub last_reply_peak_mlx_memory_bytes: Option<u64>,
    /// Writing speed of the last finished reply from the currently loaded
    /// model, in tokens per second; `None` before this loaded model has
    /// finished a reply, so Observatory never attributes a previous model's
    /// speed or a multi-model session average to the loaded model (#3340).
    pub last_reply_generation_tok_per_second: Option<f64>,
    /// Which model is loading. Every wholesale health replacement (ready, idle,
    /// unavailable) rebuilds this as `None`, so a finished or failed load never leaves
    /// a stale report behind.
    pub model_load_in_flight: Option<ipc_protocol::ModelLoadInFlight>,
    /// Advances with every progress report from a chat or image request, so a caller
    /// waiting on its own silent connection can see that the worker is still moving. A
    /// wholesale health replacement restarts it, which reads as one more change.
    pub request_progress_count: u64,
    /// Concrete topology retained independently of transient request progress.
    pub expert_residency: Option<ExpertResidencySnapshot>,
    /// Feature settings explicitly acknowledged by the currently running worker.
    pub worker_runtime_feature_configuration: Option<WorkerRuntimeFeatureConfiguration>,
    /// Latest persistent astro SSD prompt cache observability stats from the worker.
    pub astro_ssd_prompt_cache_stats: Option<WorkerEvent>,
    /// Daemon-accumulated expert-streaming observatory state (issue #1693's
    /// user-facing surface): latest snapshot, session token totals, and the
    /// bounded mode-transition feed.
    pub expert_streaming_observatory: expert_streaming::ExpertStreamingObservatory,
    /// Latest worker-owned MLX allocator observation, regardless of request lifecycle phase.
    pub latest_mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
    /// Immutable maximum reported by the worker's macOS/MLX startup probe.
    pub machine_mlx_memory_ceiling_bytes: u64,
    /// GPU memory macOS granted the worker as a wired pool, when a wired
    /// claim was granted. `None` means pageable serving. The effective
    /// ceiling never exceeds this budget, so the status surface can name the
    /// operating-system bound whenever it clamps the configured ceiling
    /// (issue #1282).
    pub wired_residency_budget_bytes: Option<u64>,
    /// Safe idle lower bound reported by the loaded model or idle worker.
    pub minimum_mlx_memory_ceiling_bytes: u64,
    /// Candidate generation waiting for the worker to answer its memory update.
    pub pending_configuration_generation: Option<String>,
    /// Newest astro SSD prompt cache clear request queued behind the active generation.
    pub pending_astro_ssd_prompt_cache_clear: Option<PendingAstroSsdPromptCacheClear>,
    /// Bounded last live-memory control failure. Cleared by a later success.
    pub mlx_memory_limit_error: Option<String>,
    pub mlx_memory_ceiling_bytes: u64,
    pub serving_session: ServingSessionSnapshot,
}

impl WorkerHealthSnapshot {
    /// Builds a ready snapshot from the worker's enriched readiness event.
    #[must_use]
    pub fn ready_with_model(
        model_id: String,
        capabilities: impl Into<WorkerModelCapabilities>,
    ) -> Self {
        Self {
            status: WorkerHealthStatus::Ready,
            activity: WorkerActivity::Idle,
            ready_model_id: Some(model_id),
            unloading_model_id: None,
            ready_model_capabilities: Some(capabilities.into()),
            active_request_progress: None,
            expert_memory_mode: None,
            neural_engine_prefill: None,
            draft_model: None,
            custom_metal_kernels: None,
            prompt_processing_chunk: None,
            last_reply_drafting: None,
            session_drafting: ipc_protocol::RequestDraftingStatistics::NONE,
            last_reply_peak_mlx_memory_bytes: None,
            last_reply_generation_tok_per_second: None,
            model_load_in_flight: None,
            request_progress_count: 0,
            expert_residency: None,
            worker_runtime_feature_configuration: None,
            astro_ssd_prompt_cache_stats: None,
            expert_streaming_observatory: expert_streaming::ExpertStreamingObservatory::empty(),
            latest_mlx_memory_snapshot: None,
            machine_mlx_memory_ceiling_bytes: 0,
            wired_residency_budget_bytes: None,
            minimum_mlx_memory_ceiling_bytes: 1,
            pending_configuration_generation: None,
            pending_astro_ssd_prompt_cache_clear: None,
            mlx_memory_limit_error: None,
            mlx_memory_ceiling_bytes: 0,
            serving_session: ServingSessionSnapshot::empty(),
        }
    }

    /// Builds a fresh resident-model snapshot without resetting daemon-session totals.
    #[must_use]
    pub fn ready_with_replacement_model(
        model_id: String,
        capabilities: impl Into<WorkerModelCapabilities>,
        minimum_mlx_memory_ceiling_bytes: u64,
        previous_health_snapshot: &Self,
    ) -> Self {
        let mut replacement_health_snapshot = Self::ready_with_model(model_id, capabilities);
        replacement_health_snapshot.mlx_memory_ceiling_bytes =
            previous_health_snapshot.mlx_memory_ceiling_bytes;
        replacement_health_snapshot.machine_mlx_memory_ceiling_bytes =
            previous_health_snapshot.machine_mlx_memory_ceiling_bytes;
        replacement_health_snapshot.wired_residency_budget_bytes =
            previous_health_snapshot.wired_residency_budget_bytes;
        replacement_health_snapshot.minimum_mlx_memory_ceiling_bytes =
            minimum_mlx_memory_ceiling_bytes;
        replacement_health_snapshot.pending_astro_ssd_prompt_cache_clear = previous_health_snapshot
            .pending_astro_ssd_prompt_cache_clear
            .clone();
        replacement_health_snapshot.serving_session =
            previous_health_snapshot.serving_session.clone();
        // A replaced worker's running request did not complete here.
        replacement_health_snapshot
            .serving_session
            .clear_running_request();
        replacement_health_snapshot.worker_runtime_feature_configuration = previous_health_snapshot
            .worker_runtime_feature_configuration
            .clone();
        replacement_health_snapshot
    }

    /// Builds a ready snapshot for an idle worker that has no resident model.
    #[must_use]
    pub const fn ready_without_model(mlx_memory_ceiling_bytes: u64) -> Self {
        Self::ready_without_model_with_memory_limits(
            mlx_memory_ceiling_bytes,
            mlx_memory_ceiling_bytes,
            1,
            None,
        )
    }

    #[must_use]
    pub const fn ready_without_model_with_memory_limits(
        machine_mlx_memory_ceiling_bytes: u64,
        mlx_memory_ceiling_bytes: u64,
        minimum_mlx_memory_ceiling_bytes: u64,
        wired_residency_budget_bytes: Option<u64>,
    ) -> Self {
        Self {
            status: WorkerHealthStatus::Ready,
            activity: WorkerActivity::Idle,
            ready_model_id: None,
            unloading_model_id: None,
            ready_model_capabilities: None,
            active_request_progress: None,
            expert_memory_mode: None,
            neural_engine_prefill: None,
            draft_model: None,
            custom_metal_kernels: None,
            prompt_processing_chunk: None,
            last_reply_drafting: None,
            session_drafting: ipc_protocol::RequestDraftingStatistics::NONE,
            last_reply_peak_mlx_memory_bytes: None,
            last_reply_generation_tok_per_second: None,
            model_load_in_flight: None,
            request_progress_count: 0,
            expert_residency: None,
            worker_runtime_feature_configuration: None,
            astro_ssd_prompt_cache_stats: None,
            expert_streaming_observatory: expert_streaming::ExpertStreamingObservatory::empty(),
            latest_mlx_memory_snapshot: None,
            machine_mlx_memory_ceiling_bytes,
            wired_residency_budget_bytes,
            minimum_mlx_memory_ceiling_bytes,
            pending_configuration_generation: None,
            pending_astro_ssd_prompt_cache_clear: None,
            mlx_memory_limit_error: None,
            mlx_memory_ceiling_bytes,
            serving_session: ServingSessionSnapshot::empty(),
        }
    }

    /// Builds a non-ready snapshot.
    #[must_use]
    pub const fn unavailable(status: WorkerHealthStatus) -> Self {
        Self {
            status,
            activity: WorkerActivity::Idle,
            ready_model_id: None,
            unloading_model_id: None,
            ready_model_capabilities: None,
            active_request_progress: None,
            expert_memory_mode: None,
            neural_engine_prefill: None,
            draft_model: None,
            custom_metal_kernels: None,
            prompt_processing_chunk: None,
            last_reply_drafting: None,
            session_drafting: ipc_protocol::RequestDraftingStatistics::NONE,
            last_reply_peak_mlx_memory_bytes: None,
            last_reply_generation_tok_per_second: None,
            model_load_in_flight: None,
            request_progress_count: 0,
            expert_residency: None,
            worker_runtime_feature_configuration: None,
            astro_ssd_prompt_cache_stats: None,
            expert_streaming_observatory: expert_streaming::ExpertStreamingObservatory::empty(),
            latest_mlx_memory_snapshot: None,
            machine_mlx_memory_ceiling_bytes: 0,
            wired_residency_budget_bytes: None,
            minimum_mlx_memory_ceiling_bytes: 1,
            pending_configuration_generation: None,
            pending_astro_ssd_prompt_cache_clear: None,
            mlx_memory_limit_error: None,
            mlx_memory_ceiling_bytes: 0,
            serving_session: ServingSessionSnapshot::empty(),
        }
    }

    /// Records the startup feature policy acknowledged by this exact worker.
    #[must_use]
    pub fn with_worker_runtime_feature_configuration(
        mut self,
        worker_runtime_feature_configuration: WorkerRuntimeFeatureConfiguration,
    ) -> Self {
        self.worker_runtime_feature_configuration = Some(worker_runtime_feature_configuration);
        self
    }

    /// Builds the snapshot published while a loaded model is being freed by
    /// replacing the worker. Nothing is resident. The model being freed is
    /// named when it was known. The memory ceilings and the latest memory
    /// reading stay, so status does not flash empty while the empty worker
    /// acknowledges.
    #[must_use]
    pub const fn unloading_model_with_memory_limits(
        unloading_model_id: Option<String>,
        machine_mlx_memory_ceiling_bytes: u64,
        mlx_memory_ceiling_bytes: u64,
        minimum_mlx_memory_ceiling_bytes: u64,
        wired_residency_budget_bytes: Option<u64>,
        latest_mlx_memory_snapshot: Option<ipc_protocol::WorkerMlxMemorySnapshot>,
    ) -> Self {
        Self {
            status: WorkerHealthStatus::Unloading,
            activity: WorkerActivity::Idle,
            ready_model_id: None,
            unloading_model_id,
            ready_model_capabilities: None,
            active_request_progress: None,
            expert_memory_mode: None,
            neural_engine_prefill: None,
            draft_model: None,
            custom_metal_kernels: None,
            prompt_processing_chunk: None,
            last_reply_drafting: None,
            session_drafting: ipc_protocol::RequestDraftingStatistics::NONE,
            last_reply_peak_mlx_memory_bytes: None,
            last_reply_generation_tok_per_second: None,
            model_load_in_flight: None,
            request_progress_count: 0,
            expert_residency: None,
            worker_runtime_feature_configuration: None,
            astro_ssd_prompt_cache_stats: None,
            expert_streaming_observatory: expert_streaming::ExpertStreamingObservatory::empty(),
            latest_mlx_memory_snapshot,
            machine_mlx_memory_ceiling_bytes,
            wired_residency_budget_bytes,
            minimum_mlx_memory_ceiling_bytes,
            pending_configuration_generation: None,
            pending_astro_ssd_prompt_cache_clear: None,
            mlx_memory_limit_error: None,
            mlx_memory_ceiling_bytes,
            serving_session: ServingSessionSnapshot::empty(),
        }
    }
}
