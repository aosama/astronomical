use std::future::Future;

use crate::InferenceEngineError;
use ipc_protocol::{
    AstroSsdPromptCacheClearScope, ExpertMemoryMode, NeuralEnginePrefillStatus, RequestId,
    WorkerAstroSsdPromptCacheRequestDiagnostics, WorkerEvent, WorkerPromptProcessingPhase,
    WorkerPromptWorkReuse,
};

use super::EngineLoadResult;
pub use super::load_progress::{LoadProgressReporter, LoadProgressUpdate};
use crate::memory::telemetry::MlxMemoryLimitAdjustment;
use crate::memory::telemetry::MlxMemoryTelemetry;
pub use memory_policy::telemetry::ExpertResidencyTelemetry;

pub use super::neural_engine_types::{
    LiveNeuralEngineTelemetryUpdate, NeuralEngineVisionPrewarmStep,
};

/// Asynchronous inference-engine contract that keeps runtime-affine work off Tokio threads.
pub trait InferenceEngine {
    /// Architecture-specific prepared input accepted by this engine.
    type Request: PreparedInferenceRequest + Send;

    /// Loads engine resources before the worker reports readiness.
    fn load(
        &mut self,
    ) -> impl Future<Output = Result<EngineLoadResult, InferenceEngineError>> + Send;

    /// Loads engine resources while optionally streaming discrete load progress updates.
    fn load_with_progress(
        &mut self,
        progress_sender: Option<tokio::sync::mpsc::UnboundedSender<LoadProgressUpdate>>,
    ) -> impl Future<Output = Result<EngineLoadResult, InferenceEngineError>> + Send {
        drop(progress_sender);
        self.load()
    }

    /// Creates one engine-side request after prompt preprocessing and capacity reservation.
    fn start_generation(
        &mut self,
        inference_request: Self::Request,
    ) -> impl Future<Output = Result<EngineGenerationStart, InferenceEngineError>> + Send;

    /// Creates one engine-side request while optionally streaming discrete
    /// preparation or compilation progress updates (e.g. cold Neural Engine
    /// bucket compilation on first use).
    fn start_generation_with_progress(
        &mut self,
        inference_request: Self::Request,
        progress_sender: Option<tokio::sync::mpsc::UnboundedSender<LoadProgressUpdate>>,
    ) -> impl Future<Output = Result<EngineGenerationStart, InferenceEngineError>> + Send {
        drop(progress_sender);
        self.start_generation(inference_request)
    }

    /// Advances one bounded prefill or generated-token boundary.
    fn decode_next_token(
        &mut self,
        request_id: RequestId,
    ) -> impl Future<Output = Result<GeneratedToken, InferenceEngineError>> + Send;

    /// Adds tokenized model-visible feedback to the active request before decoding continues.
    fn inject_input_tokens(
        &mut self,
        request_id: RequestId,
        input_token_ids: Vec<u32>,
    ) -> impl Future<Output = Result<(), InferenceEngineError>> + Send;

    /// Cancels and releases engine-side state for one active request.
    fn cancel_generation(
        &mut self,
        request_id: RequestId,
    ) -> impl Future<Output = Result<GenerationFinalization, InferenceEngineError>> + Send;

    /// Moves work that continues after readiness one step along, returning a status
    /// a reader has not yet seen. The worker calls this only between requests.
    fn advance_neural_engine_preparation(
        &mut self,
    ) -> impl Future<Output = Result<Option<NeuralEnginePrefillStatus>, InferenceEngineError>> + Send
    {
        async move { Ok(None) }
    }

    /// Advances non-blocking idle Apple Neural Engine vision bucket prewarming
    /// one step between requests without blocking the MLX owner thread (#3799).
    fn advance_neural_engine_vision_prewarm(
        &mut self,
    ) -> impl Future<Output = Result<NeuralEngineVisionPrewarmStep, InferenceEngineError>> + Send
    {
        async move { Ok(NeuralEngineVisionPrewarmStep::DONE) }
    }

    /// Polls changed live Apple Neural Engine prefill and vision statuses during
    /// active prompt processing so `/v1/status` reflects pipelined image encodes
    /// and offloaded prompt tokens in real time (#3794).
    fn poll_live_neural_engine_telemetry(
        &mut self,
    ) -> impl Future<Output = Result<LiveNeuralEngineTelemetryUpdate, InferenceEngineError>> + Send
    {
        async move { Ok((None, None)) }
    }

    /// Submits a minimal idle GPU touch to keep Apple Silicon AGX clocks and
    /// resident pages warm during short interactive pauses between replies.
    /// The worker gates calls behind its opt-out window and macOS VM-pressure
    /// check so idle engines stay quiet under pressure or past the timeout.
    fn pulse_agx_residency(
        &mut self,
    ) -> impl Future<Output = Result<(), InferenceEngineError>> + Send {
        async move { Ok(()) }
    }

    /// Collects persistent astro SSD prompt cache observability stats for IPC emission.
    ///
    /// Returns `Ok(None)` when the engine has no astro SSD prompt cache. The
    /// worker emits `WorkerEvent::AstroSsdPromptCacheStats` only when `Some`.
    /// The default implementation returns `Ok(None)` so engines without persistent
    /// prompt storage incur no cost.
    fn collect_astro_ssd_prompt_cache_stats(
        &self,
    ) -> impl Future<Output = Result<Option<WorkerEvent>, InferenceEngineError>> + Send {
        async move { Ok(None) }
    }

    /// Clears persistent astro SSD prompt cache storage on the engine's owning context.
    ///
    /// `Ok(None)` means this engine has no open astro SSD prompt cache store, allowing the worker
    /// to fall back to its startup-configured global astro SSD prompt cache root.
    fn clear_astro_ssd_prompt_cache(
        &mut self,
        _model_id: Option<String>,
        _clear_scope: AstroSsdPromptCacheClearScope,
    ) -> impl Future<Output = Result<Option<WorkerEvent>, InferenceEngineError>> + Send {
        async move { Ok(None) }
    }

    /// Collects the current idle MLX memory observation when the engine supports it.
    fn collect_mlx_memory_telemetry(
        &self,
    ) -> impl Future<Output = Result<Option<MlxMemoryTelemetry>, InferenceEngineError>> + Send {
        async move { Ok(None) }
    }

    /// Whether this engine runs completely off MLX/GPU memory (e.g. a pure
    /// Apple Neural Engine bundle), allowing the worker to keep it parked
    /// co-resident across MLX/GPU model swaps without GPU memory contention.
    #[must_use]
    fn uses_zero_mlx_gpu_memory(&self) -> bool {
        false
    }

    /// Updates the live MLX memory ceiling on the engine's owning execution context.
    fn update_mlx_memory_limit(
        &mut self,
        _requested_mlx_memory_ceiling_bytes: u64,
    ) -> impl Future<Output = Result<MlxMemoryLimitAdjustment, InferenceEngineError>> + Send {
        async move {
            Err(InferenceEngineError::Fatal {
                reason: "this engine does not support live MLX memory limits".to_owned(),
            })
        }
    }
}

/// Model-specific input that has passed prompt preparation and is ready for inference.
pub trait PreparedInferenceRequest {
    /// Returns the token count used for protocol progress reporting.
    fn prompt_token_count(&self) -> usize;

    /// Returns the effective runtime output-token ceiling resolved during prompt preparation.
    fn effective_max_output_tokens(&self) -> u16;
}

/// Synchronous architecture-specific implementation executed only on the MLX owner thread.
pub trait MlxInferenceExecution: 'static {
    /// Architecture-specific prepared input accepted by this execution owner.
    type Request: PreparedInferenceRequest + Send + 'static;

    /// Whether this execution prepares Neural Engine programs after it is
    /// ready. One that does not is answered on the caller's side, so a gone
    /// owner thread is never reported as a stopped preparation it never had.
    const PREPARES_NEURAL_ENGINE_PROGRAMS: bool = false;

    /// Whether this execution allocates zero MLX or GPU memory (pure Apple
    /// Neural Engine execution).
    const USES_ZERO_MLX_GPU_MEMORY: bool = false;

    /// Loads model resources on the owning MLX thread.
    fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError>;

    /// Loads model resources while reporting discrete progress ticks.
    fn load_with_progress(
        &mut self,
        _progress: &LoadProgressReporter,
    ) -> Result<EngineLoadResult, InferenceEngineError> {
        self.load()
    }

    /// Starts one prepared request.
    fn start_generation(
        &mut self,
        inference_request: Self::Request,
    ) -> Result<EngineGenerationStart, InferenceEngineError>;

    /// Starts one prepared request while reporting discrete compilation or
    /// preparation progress ticks when lazy resources must be built first.
    fn start_generation_with_progress(
        &mut self,
        inference_request: Self::Request,
        _progress: &LoadProgressReporter,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        self.start_generation(inference_request)
    }

    /// Advances one bounded prompt-processing or token-generation boundary.
    fn decode_next_token(
        &mut self,
        request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError>;

    /// Injects model-visible feedback into the active request.
    fn inject_input_tokens(
        &mut self,
        request_id: RequestId,
        input_token_ids: Vec<u32>,
    ) -> Result<(), InferenceEngineError>;

    /// Releases active request state.
    fn cancel_generation(
        &mut self,
        request_id: RequestId,
    ) -> Result<GenerationFinalization, InferenceEngineError>;

    /// Moves work that continues after readiness one step along.
    fn advance_neural_engine_preparation(&mut self) -> Option<NeuralEnginePrefillStatus> {
        None
    }

    /// Advances non-blocking idle Apple Neural Engine vision bucket prewarming
    /// one step between requests (#3799).
    fn advance_neural_engine_vision_prewarm(&mut self) -> NeuralEngineVisionPrewarmStep {
        NeuralEngineVisionPrewarmStep::DONE
    }

    /// Polls changed live Apple Neural Engine prefill counters and vision status
    /// mid-request without releasing or mutating running handles (#3794).
    fn poll_live_neural_engine_telemetry(&mut self) -> LiveNeuralEngineTelemetryUpdate {
        (None, None)
    }

    /// Submits a minimal idle GPU touch on the MLX owner thread when a model is
    /// resident and no request is active.
    fn pulse_agx_residency(&mut self) {}

    /// Reports optional persistent astro SSD prompt cache state.
    fn collect_astro_ssd_prompt_cache_stats(
        &self,
    ) -> Result<Option<WorkerEvent>, InferenceEngineError> {
        Ok(None)
    }

    /// Clears persistent astro SSD prompt cache storage owned by this execution context.
    fn clear_astro_ssd_prompt_cache(
        &mut self,
        _model_id: Option<String>,
        _clear_scope: AstroSsdPromptCacheClearScope,
    ) -> Result<Option<WorkerEvent>, InferenceEngineError> {
        Ok(None)
    }

    /// Reports optional live MLX memory telemetry.
    fn collect_mlx_memory_telemetry(
        &self,
    ) -> Result<Option<MlxMemoryTelemetry>, InferenceEngineError> {
        Ok(None)
    }

    /// Updates the active MLX memory ceiling.
    fn update_mlx_memory_limit(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
    ) -> Result<MlxMemoryLimitAdjustment, InferenceEngineError>;
}

/// Engine-side metadata reported when one generation request starts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EngineGenerationStart {
    astro_ssd_prompt_cache_restored_token_count: u32,
    restored_prompt_prefix_token_count: u32,
    expert_memory_mode: Option<ExpertMemoryMode>,
    prompt_processing_phase: Option<WorkerPromptProcessingPhase>,
    astro_ssd_prompt_cache_diagnostics: Option<WorkerAstroSsdPromptCacheRequestDiagnostics>,
}

impl EngineGenerationStart {
    /// Builds start metadata with the prompt tokens restored from astro SSD prompt cache.
    #[must_use]
    pub const fn new(astro_ssd_prompt_cache_restored_token_count: u32) -> Self {
        Self {
            astro_ssd_prompt_cache_restored_token_count,
            restored_prompt_prefix_token_count: astro_ssd_prompt_cache_restored_token_count,
            expert_memory_mode: None,
            prompt_processing_phase: Some(WorkerPromptProcessingPhase::Target),
            astro_ssd_prompt_cache_diagnostics: None,
        }
    }

    #[must_use]
    pub const fn with_expert_memory_mode(
        astro_ssd_prompt_cache_restored_token_count: u32,
        expert_memory_mode: ExpertMemoryMode,
    ) -> Self {
        Self {
            astro_ssd_prompt_cache_restored_token_count,
            restored_prompt_prefix_token_count: astro_ssd_prompt_cache_restored_token_count,
            expert_memory_mode: Some(expert_memory_mode),
            prompt_processing_phase: Some(WorkerPromptProcessingPhase::Target),
            astro_ssd_prompt_cache_diagnostics: None,
        }
    }

    /// Records the complete logical prompt prefix whose processing state was restored.
    #[must_use]
    pub const fn with_restored_prompt_prefix_token_count(
        mut self,
        restored_prompt_prefix_token_count: u32,
    ) -> Self {
        self.restored_prompt_prefix_token_count = restored_prompt_prefix_token_count;
        self
    }

    /// Returns the number of prompt tokens restored from astro SSD prompt cache.
    #[must_use]
    pub const fn astro_ssd_prompt_cache_restored_token_count(&self) -> u32 {
        self.astro_ssd_prompt_cache_restored_token_count
    }

    /// Returns the logical prompt prefix already represented by restored engine state.
    #[must_use]
    pub const fn restored_prompt_prefix_token_count(&self) -> u32 {
        self.restored_prompt_prefix_token_count
    }

    #[must_use]
    pub const fn expert_memory_mode(&self) -> Option<ExpertMemoryMode> {
        self.expert_memory_mode
    }

    /// Records the model that will process the next prompt phase.
    #[must_use]
    pub const fn with_prompt_processing_phase(
        mut self,
        prompt_processing_phase: Option<WorkerPromptProcessingPhase>,
    ) -> Self {
        self.prompt_processing_phase = prompt_processing_phase;
        self
    }

    #[must_use]
    pub const fn prompt_processing_phase(&self) -> Option<WorkerPromptProcessingPhase> {
        self.prompt_processing_phase
    }

    #[must_use]
    pub fn with_astro_ssd_prompt_cache_diagnostics(
        mut self,
        astro_ssd_prompt_cache_diagnostics: Option<WorkerAstroSsdPromptCacheRequestDiagnostics>,
    ) -> Self {
        self.astro_ssd_prompt_cache_diagnostics = astro_ssd_prompt_cache_diagnostics;
        self
    }

    #[must_use]
    pub const fn astro_ssd_prompt_cache_diagnostics(
        &self,
    ) -> Option<&WorkerAstroSsdPromptCacheRequestDiagnostics> {
        self.astro_ssd_prompt_cache_diagnostics.as_ref()
    }
}

/// One decoder layer's retained expert identities captured for observatory.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ExpertLayerTopology {
    pub layer_index: u32,
    pub retained_expert_ids: Vec<u32>,
    pub retained_payload_bytes: u64,
    pub is_complete_layer: bool,
    pub covered_demand: u64,
}

/// Session-scoped expert-streaming measurements captured at finalization.
///
/// Counters accumulate across every generation of the current engine load,
/// recorded always-on at the same central sites the diagnostics attribution
/// reads, so observatory value panels never depend on diagnostics being
/// enabled.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExpertStreamingStats {
    pub model_id: Option<String>,
    pub expert_memory_mode: ExpertMemoryMode,
    pub total_layer_count: u32,
    pub resident_expert_count: u32,
    pub resident_expert_payload_bytes: u64,
    /// Expert-library bytes if every sparse expert were resident.
    pub complete_expert_payload_byte_count: u64,
    /// Experts in one sparse layer.
    pub expert_capacity: u32,
    pub layer_topology: Vec<ExpertLayerTopology>,
    pub retained_route_assignment_count: u64,
    pub storage_route_assignment_count: u64,
    /// Decode coverage is classified once per layer per token; these count
    /// layer-tokens, not tokens (issue #1715).
    pub hot_route_fully_covered_layer_token_count: u64,
    pub hot_route_partially_covered_layer_token_count: u64,
    pub hot_route_missed_layer_token_count: u64,
    pub expert_source_read_call_count: u64,
    pub expert_source_read_byte_count: u64,
    pub expert_source_read_elapsed_nanoseconds: u64,
    /// Positional-read time attributable to prefill page streams.
    pub prefill_source_read_elapsed_nanoseconds: u64,
    /// Positional-read time attributable to decode page streams; the
    /// time-saved estimate divides only these seconds by decode misses.
    pub decode_source_read_elapsed_nanoseconds: u64,
    /// Physical disk bytes the process read since expert streaming began,
    /// or `None` when the platform cannot sample process I/O.
    pub expert_source_physical_disk_read_bytes: Option<u64>,
    pub avoided_complete_layer_source_bytes: u64,
    pub mandatory_prefill_source_bytes: u64,
    pub mandatory_decode_source_bytes: u64,
    pub prompt_token_count: u64,
    pub generated_token_count: u64,
    /// How the reply that just finished used the caches, token by token.
    pub last_reply_memory_record: Option<ipc_protocol::ReplyMemoryRecord>,
}

impl Default for ExpertStreamingStats {
    /// Zero state for engines without expert streaming: nothing retained,
    /// every layer represented as absent from the topology.
    fn default() -> Self {
        Self {
            model_id: None,
            expert_memory_mode: ExpertMemoryMode::Paged,
            total_layer_count: 0,
            resident_expert_count: 0,
            resident_expert_payload_bytes: 0,
            complete_expert_payload_byte_count: 0,
            expert_capacity: 0,
            layer_topology: Vec::new(),
            retained_route_assignment_count: 0,
            storage_route_assignment_count: 0,
            hot_route_fully_covered_layer_token_count: 0,
            hot_route_partially_covered_layer_token_count: 0,
            hot_route_missed_layer_token_count: 0,
            expert_source_read_call_count: 0,
            expert_source_read_byte_count: 0,
            expert_source_read_elapsed_nanoseconds: 0,
            prefill_source_read_elapsed_nanoseconds: 0,
            decode_source_read_elapsed_nanoseconds: 0,
            expert_source_physical_disk_read_bytes: None,
            avoided_complete_layer_source_bytes: 0,
            mandatory_prefill_source_bytes: 0,
            mandatory_decode_source_bytes: 0,
            prompt_token_count: 0,
            generated_token_count: 0,
            last_reply_memory_record: None,
        }
    }
}

impl ExpertStreamingStats {
    /// Returns whether any expert-streaming evidence exists for this engine.
    #[must_use]
    pub const fn has_streaming_evidence(&self) -> bool {
        self.total_layer_count > 0 || self.resident_expert_count > 0
    }
}

/// Final engine state available after a generation ends or is cancelled.
///
/// Not `Copy` since expert-streaming stats carry a heap topology; consumers
/// receive it once by value at the emission boundary.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct GenerationFinalization {
    expert_memory_mode: Option<ExpertMemoryMode>,
    mlx_memory_telemetry: Option<MlxMemoryTelemetry>,
    expert_residency_telemetry: Option<ExpertResidencyTelemetry>,
    expert_streaming_stats: Option<Box<ExpertStreamingStats>>,
    /// What drafting did for this reply; `None` when it never drafted.
    drafting_statistics: Option<ipc_protocol::RequestDraftingStatistics>,
    /// Updated multi-slot status (including retained live session count and
    /// slot-0 protection telemetry) after finalizing this generation.
    parallel_slots_status: Option<ipc_protocol::ParallelSlotsStatus>,
}

impl GenerationFinalization {
    #[must_use]
    pub const fn new(
        expert_memory_mode: Option<ExpertMemoryMode>,
        mlx_memory_telemetry: Option<MlxMemoryTelemetry>,
        expert_residency_telemetry: Option<ExpertResidencyTelemetry>,
    ) -> Self {
        Self {
            expert_memory_mode,
            mlx_memory_telemetry,
            expert_residency_telemetry,
            expert_streaming_stats: None,
            drafting_statistics: None,
            parallel_slots_status: None,
        }
    }

    #[must_use]
    pub fn with_parallel_slots_status(
        mut self,
        parallel_slots_status: Option<ipc_protocol::ParallelSlotsStatus>,
    ) -> Self {
        self.parallel_slots_status = parallel_slots_status;
        self
    }

    #[must_use]
    pub fn parallel_slots_status(&self) -> Option<&ipc_protocol::ParallelSlotsStatus> {
        self.parallel_slots_status.as_ref()
    }

    /// Attaches what drafting did for this reply, when it drafted or recorded
    /// why drafting was skipped.
    #[must_use]
    pub fn with_drafting_statistics(
        mut self,
        drafting_statistics: ipc_protocol::RequestDraftingStatistics,
    ) -> Self {
        self.drafting_statistics = drafting_statistics
            .has_report()
            .then_some(drafting_statistics);
        self
    }

    /// What drafting did for this reply; `None` when no drafter applied and
    /// no round ran.
    #[must_use]
    pub const fn drafting_statistics(&self) -> Option<ipc_protocol::RequestDraftingStatistics> {
        self.drafting_statistics
    }

    /// Attaches session expert-streaming stats without disturbing `Copy`.
    #[must_use]
    pub fn with_expert_streaming_stats(
        mut self,
        expert_streaming_stats: Option<Box<ExpertStreamingStats>>,
    ) -> Self {
        self.expert_streaming_stats = expert_streaming_stats;
        self
    }

    /// Adds the finished reply's memory record to the session stats, when
    /// this engine reports session stats at all.
    #[must_use]
    pub fn with_reply_memory_record(
        mut self,
        reply_memory_record: ipc_protocol::ReplyMemoryRecord,
    ) -> Self {
        if let Some(expert_streaming_stats) = self.expert_streaming_stats.as_mut() {
            expert_streaming_stats.last_reply_memory_record = Some(reply_memory_record);
        }
        self
    }

    #[must_use]
    pub fn expert_streaming_stats(&self) -> Option<&ExpertStreamingStats> {
        self.expert_streaming_stats.as_deref()
    }

    #[must_use]
    pub const fn expert_memory_mode(&self) -> Option<ExpertMemoryMode> {
        self.expert_memory_mode
    }

    #[must_use]
    pub const fn mlx_memory_telemetry(&self) -> Option<MlxMemoryTelemetry> {
        self.mlx_memory_telemetry
    }

    #[must_use]
    pub const fn expert_residency_telemetry(&self) -> Option<ExpertResidencyTelemetry> {
        self.expert_residency_telemetry
    }

    /// Placement, memory, and residency are the pre-session facts. Streaming
    /// stats are a separate report, so they stay out of this predicate and
    /// the caller combines the two answers.
    #[must_use]
    const fn has_placement_or_memory_telemetry(&self) -> bool {
        self.expert_memory_mode.is_some()
            || self.mlx_memory_telemetry.is_some()
            || self.expert_residency_telemetry.is_some()
    }

    #[must_use]
    pub const fn has_reportable_state(&self) -> bool {
        self.has_placement_or_memory_telemetry() || self.expert_streaming_stats.is_some()
    }
}

/// One bounded progress boundary from the engine.
// The inline `Option<MlxMemoryTelemetry>` carries the seating array so a
// residency sample stays `Copy` on the hot path; boxing it would trade a
// size gap on a transient value for an allocation per decode token.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GeneratedToken {
    /// A generated token ID that must be decoded by the active model processor.
    TokenId {
        token_id: u32,
        is_reasoning_token: bool,
        expert_memory_mode: Option<ExpertMemoryMode>,
        mlx_memory_telemetry: Option<MlxMemoryTelemetry>,
        /// Wall-clock duration of the first decode forward, emitted exactly once.
        first_decode_forward_elapsed_millis: Option<u64>,
        /// Present only after the engine has released this request. The worker
        /// reports the finalization but must not cancel the engine again.
        /// Boxed because it embeds full memory and expert-residency telemetry
        /// (including the 128-entry seating array) yet appears on a single
        /// terminal token; boxing keeps every decode token from moving it.
        generation_finalization: Option<Box<GenerationFinalization>>,
    },
    /// One bounded native prefill chunk completed without producing a token yet.
    PrefillProgress {
        /// Tokens processed by this chunk alone. The worker accumulates these
        /// per-chunk deltas into the request-wide prefill cursor; returning a
        /// cumulative count instead double-counts every earlier chunk and pins
        /// the status surface at 100% long before prefill completes.
        processed_token_count: u32,
        elapsed_millis: u64,
        /// Time spent evaluating the model, excluding allocator cleanup and telemetry.
        forward_prefill_chunk_elapsed_millis: u64,
        /// Selected `prefill_chunk_tokens` used for this completed prompt-processing chunk.
        completed_prefill_chunk_tokens: u32,
        mlx_memory_telemetry: Option<MlxMemoryTelemetry>,
        /// Current retained-expert ownership after this chunk.
        expert_residency_telemetry: Option<ExpertResidencyTelemetry>,
        expert_memory_mode: Option<ExpertMemoryMode>,
        prompt_work_reuse: WorkerPromptWorkReuse,
        astro_ssd_prompt_cache_diagnostics: Option<WorkerAstroSsdPromptCacheRequestDiagnostics>,
        /// Where this chunk ran, when the model has Neural Engine programs attached.
        neural_engine_chunk: Option<ipc_protocol::NeuralEngineChunkReport>,
        /// Present while a prompt is read one layer at a time: how many
        /// layers are done. Such an event reports no finished tokens.
        prompt_layer_progress: Option<ipc_protocol::WorkerPromptLayerProgress>,
    },
    /// A confirmed prompt phase is about to begin before its blocking model work.
    PromptProcessingPhaseStarted {
        prompt_processing_phase: WorkerPromptProcessingPhase,
        total_token_count: u32,
    },
    /// Prefill is complete and the engine is about to reconcile expert ownership
    /// before decode.
    ///
    /// When a residency is present, the memory observation is captured at the
    /// same owner-thread instant so the public status never pairs fresh
    /// residency with a stale prefill-era measurement (issue #337). An engine
    /// that announces before reconciling sends neither.
    GenerationPreparationStarted {
        expert_residency: Option<ExpertResidencyTelemetry>,
        mlx_memory_telemetry: Option<crate::memory::telemetry::MlxMemoryTelemetry>,
    },
    /// Engine-side end-of-sequence without an explicit token ID.
    EndOfSequence,
}

impl GeneratedToken {
    /// Attaches final post-cleanup state to the terminal generated token.
    #[must_use]
    pub fn with_generation_finalization(
        mut self,
        generation_finalization: GenerationFinalization,
    ) -> Self {
        if let Self::TokenId {
            expert_memory_mode,
            generation_finalization: generated_token_finalization,
            ..
        } = &mut self
        {
            *expert_memory_mode = generation_finalization.expert_memory_mode();
            *generated_token_finalization = Some(Box::new(generation_finalization));
        }
        self
    }
}

#[cfg(test)]
#[path = "contract_tests.rs"]
mod tests;
