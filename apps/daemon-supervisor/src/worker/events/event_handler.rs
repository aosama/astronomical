//! Dispatches typed worker events to daemon-owned request and health state.
//!
//! Process-scoped events (memory samples, readiness) are valid whenever their
//! payload is valid. Generation-scoped events additionally require a matching
//! active request. Model-swap waiting delegates here, cancellation draining
//! shares `try_apply_health_publication_event`, and recovery/candidate startup
//! handshakes share `is_health_publication_event` so every loop enforces the
//! same allowlist for unsolicited telemetry and model-state events.

use ipc_protocol::WorkerEvent;
use std::sync::{Arc, RwLock};

use crate::worker::request_event_dispatch::{
    dispatch_single_shot_worker_event, dispatch_stepped_event,
};
use tokio::time::Instant;

use crate::{
    CompletionAttributionLog, GenerationPerformanceLog, WorkerControlError, WorkerHealthSnapshot,
    worker::chat_event_handler::dispatch_chat_generation_event,
    worker::health::{
        clear_latest_mlx_memory_snapshot, publish_astro_ssd_prompt_cache_stats,
        publish_custom_metal_kernels, publish_draft_model, publish_expert_memory_mode,
        publish_expert_streaming_stats, publish_latest_mlx_memory_snapshot,
        publish_mlx_memory_limit_changed, publish_mlx_memory_limit_rejection,
        publish_model_load_in_flight, publish_neural_engine_prefill, publish_neural_engine_vision,
        publish_parallel_slots, publish_prompt_processing_chunk, publish_worker_expert_residency,
    },
    worker::loop_types::ActiveWorkerRequest,
};

/// Request lifecycle context when applying a process-scoped health or
/// model-state event. Making the three states explicit prevents callers from
/// combining `None` with a contradictory `has_active_request = true` flag.
pub(in crate::worker) enum HealthPublicationRequestContext<'a> {
    /// No request is running (startup, idle, or model swap). A `ModelLoadInFlight`
    /// event clears stale loaded-model metadata for the incoming model.
    Idle,
    /// A request is actively running and may fold `MlxMemorySample` peaks into
    /// its record; `ModelLoadInFlight` preserves loaded-model metadata.
    Active(&'a mut ActiveWorkerRequest),
    /// A request was just taken for cancellation and is draining. Peak folding
    /// is skipped, while `ModelLoadInFlight` still preserves loaded-model metadata.
    Cancelling,
}

impl<'a> HealthPublicationRequestContext<'a> {
    fn from_active_request(active_request: &'a mut Option<ActiveWorkerRequest>) -> Self {
        match active_request.as_mut() {
            Some(request) => Self::Active(request),
            None => Self::Idle,
        }
    }

    const fn preserves_loaded_model_metadata(&self) -> bool {
        !matches!(self, Self::Idle)
    }

    fn into_active_request(self) -> Option<&'a mut ActiveWorkerRequest> {
        match self {
            Self::Active(request) => Some(request),
            Self::Idle | Self::Cancelling => None,
        }
    }
}

/// Outcome of attempting to handle a process-scoped health or observability
/// event before checking request-scoped, control-plane, or lifecycle events.
pub(in crate::worker) enum HealthEventDispatch {
    Applied,
    /// Boxed to keep the enum compact because `WorkerEvent` is over 1 KiB.
    Unhandled(Box<WorkerEvent>),
}

/// Top-level routing category for every `WorkerEvent`. Keeping the exhaustive
/// classification in one place ensures serving, cancellation draining, and
/// recovery/candidate startup handshakes share the exact same allowlist for
/// unsolicited telemetry and model-state reports, while keeping serialized
/// control-plane acknowledgements (`ControlAck`) handled strictly by
/// `handle_worker_event`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WorkerEventCategory {
    HealthPublication,
    ControlAck,
    Readiness,
    WaitedFor,
    ChatGenerationProgress,
    ChatGenerationLifecycle,
    Stepped,
    SingleShot,
}

/// Classifies every `WorkerEvent` exhaustively without a wildcard so adding a
/// new variant requires choosing its routing category at compile time.
fn classify_worker_event(worker_event: &WorkerEvent) -> WorkerEventCategory {
    match worker_event {
        WorkerEvent::ExpertMemoryModeChanged { .. }
        | WorkerEvent::NeuralEnginePrefillChanged { .. }
        | WorkerEvent::NeuralEngineVisionChanged { .. }
        | WorkerEvent::DraftModelChanged { .. }
        | WorkerEvent::CustomMetalKernelsChanged { .. }
        | WorkerEvent::PromptProcessingChunkChanged { .. }
        | WorkerEvent::ParallelSlotsChanged { .. }
        | WorkerEvent::NeuralEngineChunkFinished { .. }
        | WorkerEvent::ModelLoadInFlight { .. }
        | WorkerEvent::MlxMemorySample { .. }
        | WorkerEvent::AstroSsdPromptCacheStats { .. }
        | WorkerEvent::ExpertStreamingStats { .. } => WorkerEventCategory::HealthPublication,
        WorkerEvent::RuntimeFeatureConfigurationApplied { .. }
        | WorkerEvent::MlxMemoryLimitChanged { .. }
        | WorkerEvent::MlxMemoryLimitRejected { .. } => WorkerEventCategory::ControlAck,
        WorkerEvent::Ready { .. } | WorkerEvent::Idle { .. } => WorkerEventCategory::Readiness,
        WorkerEvent::ModelSwapped { .. }
        | WorkerEvent::ModelSwapFailed { .. }
        | WorkerEvent::AstroSsdPromptCacheCleared { .. }
        | WorkerEvent::NgramDatabaseProgress { .. }
        | WorkerEvent::NgramDatabaseCompleted { .. }
        | WorkerEvent::NgramDatabaseFailed { .. } => WorkerEventCategory::WaitedFor,
        WorkerEvent::Output { .. }
        | WorkerEvent::PromptPreparationProgress { .. }
        | WorkerEvent::PrefillProgress { .. }
        | WorkerEvent::GenerationPreparationStarted { .. }
        | WorkerEvent::GenerationProgress { .. }
        | WorkerEvent::FirstDecodeCompleted { .. }
        | WorkerEvent::PromptWorkReuse { .. }
        | WorkerEvent::DraftingReport { .. } => WorkerEventCategory::ChatGenerationProgress,
        WorkerEvent::GenerationFinalized { .. }
        | WorkerEvent::Completed { .. }
        | WorkerEvent::Failed { .. } => WorkerEventCategory::ChatGenerationLifecycle,
        WorkerEvent::ImageGenerationProgress { .. }
        | WorkerEvent::ImageGenerationCompleted { .. }
        | WorkerEvent::ImageGenerationFailed { .. }
        | WorkerEvent::ImageGenerationFinalized { .. }
        | WorkerEvent::SpeechSegmentSpoken { .. }
        | WorkerEvent::SpeechCompleted { .. }
        | WorkerEvent::SpeechFailed { .. }
        | WorkerEvent::SpeechFinalized { .. } => WorkerEventCategory::Stepped,
        WorkerEvent::DecisionsCompleted { .. }
        | WorkerEvent::DecisionTrainingProgress { .. }
        | WorkerEvent::DecisionModelTrained { .. }
        | WorkerEvent::DecisionsFailed { .. }
        | WorkerEvent::DecisionsFinalized { .. }
        | WorkerEvent::EmbeddingsCompleted { .. }
        | WorkerEvent::EmbeddingsFailed { .. }
        | WorkerEvent::EmbeddingsFinalized { .. }
        | WorkerEvent::TranscriptionCompleted { .. }
        | WorkerEvent::TranscriptionFailed { .. }
        | WorkerEvent::TranscriptionFinalized { .. } => WorkerEventCategory::SingleShot,
    }
}

/// Returns whether `worker_event` is an unsolicited process-scoped health,
/// telemetry, or model-state event. Shared by recovery and candidate startup
/// handshakes so they cannot drift from `handle_worker_event` or cancellation
/// draining.
#[must_use]
pub(in crate::worker) fn is_health_publication_event(worker_event: &WorkerEvent) -> bool {
    classify_worker_event(worker_event) == WorkerEventCategory::HealthPublication
}

/// Returns whether `worker_event` is a non-terminal chat progress event.
/// Shared by cancellation draining so adding a chat progress variant (such as
/// `PromptPreparationProgress`) cannot drift from the drain allowlist and kill
/// a healthy worker.
#[must_use]
pub(in crate::worker) fn is_chat_progress_event(worker_event: &WorkerEvent) -> bool {
    classify_worker_event(worker_event) == WorkerEventCategory::ChatGenerationProgress
}

/// Applies `worker_event` when it is an unsolicited process-scoped health,
/// telemetry, or model-state event, and returns it untouched otherwise.
///
/// Serialized control-plane acknowledgements (`RuntimeFeatureConfigurationApplied`,
/// `MlxMemoryLimitChanged`, `MlxMemoryLimitRejected`) are intentionally returned
/// as `Unhandled` so cancellation draining does not accept unsolicited control
/// responses or bypass relaunch-ceiling tracking. Shared by cancellation draining
/// so in-flight status reports (such as `PromptProcessingChunkChanged`) never
/// kill a healthy worker due to a competing allowlist.
pub(in crate::worker) fn try_apply_health_publication_event(
    worker_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    request_context: HealthPublicationRequestContext<'_>,
) -> HealthEventDispatch {
    if is_health_publication_event(&worker_event) {
        apply_health_publication_event(worker_event, health_snapshot, request_context);
        HealthEventDispatch::Applied
    } else {
        HealthEventDispatch::Unhandled(Box::new(worker_event))
    }
}

/// Applies one typed worker event to daemon-owned request and health state.
///
/// Process-scoped events such as memory samples are valid whenever their own
/// payload is valid. Generation-scoped events additionally require a matching
/// active request. Model-swap waiting delegates here, cancellation draining
/// shares `try_apply_health_publication_event`, and recovery/candidate startup
/// handshakes share `is_health_publication_event`, so every loop enforces the
/// same health-publication allowlist.
pub(in crate::worker) fn handle_worker_event(
    worker_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    is_ready: &mut bool,
    model_load_deadline: &mut Option<Instant>,
    active_request: &mut Option<ActiveWorkerRequest>,
    performance_log: &mut GenerationPerformanceLog,
    completion_log: &mut CompletionAttributionLog,
) -> Result<(), WorkerControlError> {
    match classify_worker_event(&worker_event) {
        WorkerEventCategory::HealthPublication => {
            apply_health_publication_event(
                worker_event,
                health_snapshot,
                HealthPublicationRequestContext::from_active_request(active_request),
            );
            Ok(())
        }
        WorkerEventCategory::ControlAck => {
            apply_control_acknowledgement_event(worker_event, health_snapshot)
        }
        WorkerEventCategory::Readiness => {
            crate::worker::readiness_event::apply_worker_readiness_event(
                worker_event,
                health_snapshot,
                is_ready,
                active_request,
                model_load_deadline,
            )?;
            Ok(())
        }
        WorkerEventCategory::WaitedFor => Err(outside_its_wait_violation(&worker_event)),
        WorkerEventCategory::ChatGenerationProgress
        | WorkerEventCategory::ChatGenerationLifecycle => dispatch_chat_generation_event(
            worker_event,
            health_snapshot,
            active_request,
            performance_log,
            completion_log,
        ),
        WorkerEventCategory::Stepped => dispatch_stepped_event(
            worker_event,
            health_snapshot,
            active_request,
            performance_log,
        ),
        WorkerEventCategory::SingleShot => {
            dispatch_single_shot_worker_event(worker_event, health_snapshot, active_request)
        }
    }
}

/// Applies serialized control-plane acknowledgements (runtime feature
/// configuration and MLX memory-limit outcomes). `classify_worker_event` routes
/// only these three events here.
fn apply_control_acknowledgement_event(
    control_ack_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
) -> Result<(), WorkerControlError> {
    match control_ack_event {
        runtime_feature_event @ WorkerEvent::RuntimeFeatureConfigurationApplied { .. } => {
            apply_runtime_feature_configuration(runtime_feature_event, health_snapshot)
        }
        memory_limit_event => {
            apply_memory_limit_event(memory_limit_event, health_snapshot);
            Ok(())
        }
    }
}

/// Applies the unsolicited events that publish what the worker reports about
/// itself: the loaded model's execution state, memory samples, and the
/// `astro_ssd_prompt_cache` and expert-streaming observations.
/// `classify_worker_event` routes only these events here.
fn apply_health_publication_event(
    health_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    request_context: HealthPublicationRequestContext<'_>,
) {
    match health_event {
        memory_sample_event @ WorkerEvent::MlxMemorySample { .. } => {
            apply_standalone_memory_sample(
                memory_sample_event,
                health_snapshot,
                request_context.into_active_request(),
            );
        }
        observability_event @ (WorkerEvent::AstroSsdPromptCacheStats { .. }
        | WorkerEvent::ExpertStreamingStats { .. }) => {
            dispatch_observability_worker_event(observability_event, health_snapshot);
        }
        // `classify_worker_event` routes nothing else here, so what remains is a
        // model-state report.
        model_state_event => {
            apply_model_state_event(
                model_state_event,
                health_snapshot,
                request_context.preserves_loaded_model_metadata(),
            );
        }
    }
}

/// Publishes `astro_ssd_prompt_cache` and expert-streaming snapshots that ride alongside
/// generation. They are observations, so they stay out of the generation match
/// and do not change request ownership.
fn dispatch_observability_worker_event(
    worker_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
) {
    if matches!(worker_event, WorkerEvent::AstroSsdPromptCacheStats { .. }) {
        publish_astro_ssd_prompt_cache_stats(health_snapshot, worker_event);
        return;
    }
    if matches!(worker_event, WorkerEvent::ExpertStreamingStats { .. }) {
        publish_expert_streaming_stats(health_snapshot, worker_event);
    }
}

/// Applies a runtime-feature acknowledgement: the acknowledged model must
/// match the published ready model, and the loaded model must not have
/// changed outside an atomic transition. Mirrors the inlined arm.
fn apply_runtime_feature_configuration(
    runtime_feature_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
) -> Result<(), WorkerControlError> {
    // Routed from `classify_worker_event`; total without a silent catch-all.
    let WorkerEvent::RuntimeFeatureConfigurationApplied {
        worker_runtime_feature_configuration,
    } = runtime_feature_event
    else {
        return Ok(());
    };
    let Ok(mut worker_health_snapshot) = health_snapshot.write() else {
        return Err(protocol_violation("worker health lock is unavailable"));
    };
    let acknowledged_model_id = worker_runtime_feature_configuration
        .loaded_model
        .as_ref()
        .map(|loaded_model| loaded_model.model_id());
    if acknowledged_model_id != worker_health_snapshot.ready_model_id.as_deref() {
        return Err(protocol_violation(
            "runtime policy acknowledgement does not match the published model",
        ));
    }
    if let Some(previous_configuration) = worker_health_snapshot
        .worker_runtime_feature_configuration
        .as_ref()
        && previous_configuration.loaded_model != worker_runtime_feature_configuration.loaded_model
    {
        return Err(protocol_violation(
            "runtime policy changed without an atomic model transition",
        ));
    }
    worker_health_snapshot.worker_runtime_feature_configuration =
        Some(worker_runtime_feature_configuration);
    Ok(())
}

/// Routes the two memory-limit outcomes, each of which owns its own handling.
fn apply_memory_limit_event(
    memory_limit_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
) {
    match memory_limit_event {
        limit_changed_event @ WorkerEvent::MlxMemoryLimitChanged { .. } => {
            apply_mlx_memory_limit_changed(limit_changed_event, health_snapshot);
        }
        limit_rejected_event @ WorkerEvent::MlxMemoryLimitRejected { .. } => {
            apply_mlx_memory_limit_rejected(limit_rejected_event, health_snapshot);
        }
        // `apply_control_acknowledgement_event` routes only the two memory-limit events here.
        _ => {}
    }
}

/// Publishes what the worker reports about the loaded model's execution state.
fn apply_model_state_event(
    model_state_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    should_preserve_loaded_model_metadata: bool,
) {
    match model_state_event {
        WorkerEvent::ExpertMemoryModeChanged { expert_memory_mode } => {
            publish_expert_memory_mode(health_snapshot, expert_memory_mode);
        }
        WorkerEvent::NeuralEngineChunkFinished { report } => {
            crate::worker::health::record_neural_engine_chunk(health_snapshot, report);
        }
        WorkerEvent::ModelLoadInFlight {
            model_load_in_flight,
        } => {
            // During startup or a model swap (no active or cancelling request),
            // the worker has already dropped the previous model and its programs.
            // During an active or cancelling request, the same model is compiling
            // lazy Neural Engine buckets on demand, so its loaded model metadata
            // stays intact.
            if !should_preserve_loaded_model_metadata {
                publish_neural_engine_prefill(health_snapshot, None);
                publish_neural_engine_vision(health_snapshot, None);
                publish_draft_model(health_snapshot, None);
                publish_custom_metal_kernels(health_snapshot, None);
                publish_prompt_processing_chunk(health_snapshot, None);
                publish_parallel_slots(health_snapshot, None);
            }
            publish_model_load_in_flight(health_snapshot, Some(model_load_in_flight));
        }
        // `apply_health_publication_event` routes only the model-state events
        // here, so what remains is the Neural Engine's report, the drafter's,
        // the custom kernels' or the prompt chunk's.
        engine_status_event => {
            crate::worker::health::publish_engine_status_event(
                health_snapshot,
                engine_status_event,
            );
        }
    }
}

/// Applies one standalone MLX memory sample: publishes the public status
/// snapshot and folds decode-phase peaks into the active chat request's
/// durable record. The fold keeps the request record at least as high as
/// anything the status endpoint shows: the MLX peak counter resets at
/// allocator cleanups, so any single snapshot can miss the true request
/// maximum.
fn apply_standalone_memory_sample(
    memory_sample_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    active_request: Option<&mut ActiveWorkerRequest>,
) {
    // Routed from `classify_worker_event`; total without a silent catch-all.
    let WorkerEvent::MlxMemorySample {
        mlx_memory_snapshot,
        expert_residency,
    } = memory_sample_event
    else {
        return;
    };
    if let Some(mlx_memory_snapshot) = mlx_memory_snapshot {
        if let Some(chat_slots) = active_request.and_then(ActiveWorkerRequest::chat_slots_mut) {
            for chat_request in chat_slots.iter_mut() {
                chat_request
                    .fold_observed_mlx_peak_memory_bytes(mlx_memory_snapshot.peak_memory_bytes);
            }
        }
        publish_latest_mlx_memory_snapshot(health_snapshot, mlx_memory_snapshot);
    } else {
        clear_latest_mlx_memory_snapshot(health_snapshot);
    }
    if let Some(expert_residency) = expert_residency {
        publish_worker_expert_residency(health_snapshot, expert_residency);
    }
}

/// Publishes an accepted memory-limit change. Mirrors the inlined arm.
fn apply_mlx_memory_limit_changed(
    memory_limit_changed_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
) {
    // Routed from `classify_worker_event`; total without a silent catch-all.
    let WorkerEvent::MlxMemoryLimitChanged {
        effective_mlx_memory_ceiling_bytes,
        minimum_mlx_memory_ceiling_bytes,
        expert_memory_mode,
        mlx_memory_snapshot,
        expert_residency,
    } = memory_limit_changed_event
    else {
        return;
    };
    crate::problem_reports::record_flight_event(
        crate::problem_reports::FlightEvent::MemoryLimitChanged {
            memory_limit_bytes: effective_mlx_memory_ceiling_bytes,
        },
    );
    publish_mlx_memory_limit_changed(
        health_snapshot,
        effective_mlx_memory_ceiling_bytes,
        minimum_mlx_memory_ceiling_bytes,
        expert_memory_mode,
        mlx_memory_snapshot,
        expert_residency,
    );
}

/// Publishes a rejected memory limit. Mirrors the inlined arm.
fn apply_mlx_memory_limit_rejected(
    memory_limit_rejected_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
) {
    // Routed from `classify_worker_event`; total without a silent catch-all.
    let WorkerEvent::MlxMemoryLimitRejected {
        minimum_mlx_memory_ceiling_bytes,
        reason,
        ..
    } = memory_limit_rejected_event
    else {
        return;
    };
    publish_mlx_memory_limit_rejection(health_snapshot, minimum_mlx_memory_ceiling_bytes, reason);
}

/// The protocol violation for an event only its own wait loop may receive
/// (a model swap's or an Astro SSD prompt-cache clear's), arriving outside
/// that wait. One arm in `handle_worker_event` keeps that function inside
/// the 80-line budget.
fn outside_its_wait_violation(waited_for_event: &WorkerEvent) -> WorkerControlError {
    match waited_for_event {
        WorkerEvent::AstroSsdPromptCacheCleared { .. } => {
            outside_astro_ssd_prompt_cache_clear_wait_violation(waited_for_event)
        }
        _ => outside_model_swap_wait_violation(waited_for_event),
    }
}

/// The protocol violation for a model-swap acknowledgement or failure that
/// arrives outside model-swap wait. Pure so the per-variant message is
/// unit-testable.
pub(in crate::worker) fn outside_model_swap_wait_violation(
    swap_wait_event: &WorkerEvent,
) -> WorkerControlError {
    let description = match swap_wait_event {
        WorkerEvent::ModelSwapped { .. } => "model swap acknowledgement outside model swap wait",
        WorkerEvent::ModelSwapFailed { .. } => "model swap failure outside model swap wait",
        _ => "unexpected event in the model-swap wait violation",
    };
    protocol_violation(description)
}

/// The protocol violation for an `astro_ssd_prompt_cache` clear acknowledgement outside
/// an `astro_ssd_prompt_cache` clear wait.
pub(in crate::worker) fn outside_astro_ssd_prompt_cache_clear_wait_violation(
    astro_ssd_prompt_cache_cleared_event: &WorkerEvent,
) -> WorkerControlError {
    let _ = astro_ssd_prompt_cache_cleared_event;
    protocol_violation(
        "astro-ssd-prompt-cache clear acknowledgement outside astro-ssd-prompt-cache clear wait",
    )
}

pub(in crate::worker) fn protocol_violation(description: &'static str) -> WorkerControlError {
    WorkerControlError::WorkerProtocolViolation { description }
}
