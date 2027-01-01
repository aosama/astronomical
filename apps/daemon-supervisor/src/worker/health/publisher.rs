//! Applies worker events to the shared daemon health snapshot.

use std::sync::{Arc, RwLock};

use ipc_protocol::{
    ExpertMemoryMode, WorkerEvent, WorkerExpertResidencySnapshot, WorkerMlxMemorySnapshot,
    WorkerPromptWorkReuse,
};

use super::{
    ActiveRequestProgress, ExpertResidencySnapshot, PendingAstroSsdPromptCacheClear,
    WorkerActivity, WorkerHealthSnapshot,
};

pub fn publish_health(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    mut worker_health_snapshot: WorkerHealthSnapshot,
) {
    if let Ok(mut health_snapshot) = health_snapshot.write() {
        preserve_expert_streaming_observatory_across_health_replacement(
            &mut worker_health_snapshot,
            &health_snapshot,
        );
        *health_snapshot = worker_health_snapshot;
    }
}

/// Wholesale replacements (idle, ready, and load transitions) rebuild every
/// field from fresh worker events. The expert-streaming observatory is
/// daemon-accumulated state, so it survives every replacement except a
/// genuine model swap: only a replacement that claims a different ready model
/// than the snapshot already holds starts a fresh engine-load session.
/// Re-ready events during a load (existing claim not yet published) must not
/// reset the feed — that path was clearing `previous_mode` on the live daemon.
fn preserve_expert_streaming_observatory_across_health_replacement(
    replacement_snapshot: &mut WorkerHealthSnapshot,
    installed_snapshot: &WorkerHealthSnapshot,
) {
    let replacement_claims_different_model = match (
        replacement_snapshot.ready_model_id.as_ref(),
        installed_snapshot.ready_model_id.as_ref(),
    ) {
        (Some(replacement_model_id), Some(ready_model_id)) => {
            replacement_model_id != ready_model_id
        }
        _ => false,
    };
    if !replacement_claims_different_model
        && replacement_snapshot
            .expert_streaming_observatory
            .latest_stats
            .is_none()
    {
        replacement_snapshot.expert_streaming_observatory =
            installed_snapshot.expert_streaming_observatory.clone();
    }
}

pub fn publish_activity(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    worker_activity: WorkerActivity,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.activity = worker_activity;
    }
}

fn is_vision_compiling(
    neural_engine_vision: Option<&ipc_protocol::NeuralEngineVisionStatus>,
) -> bool {
    matches!(
        neural_engine_vision.map(|status| status.state),
        Some(ipc_protocol::NeuralEngineVisionState::Compiling)
    )
}

fn reset_prefill_vision_compile_pause(snapshot: &mut WorkerHealthSnapshot) {
    snapshot.prefill_vision_compile_pause_millis = 0;
    snapshot.prefill_vision_compile_paused_since = None;
}

fn close_prefill_vision_compile_pause(
    snapshot: &mut WorkerHealthSnapshot,
    now: tokio::time::Instant,
) {
    if let Some(paused_since) = snapshot.prefill_vision_compile_paused_since.take() {
        let delta_millis = u64::try_from(now.saturating_duration_since(paused_since).as_millis())
            .unwrap_or(u64::MAX);
        snapshot.prefill_vision_compile_pause_millis = snapshot
            .prefill_vision_compile_pause_millis
            .saturating_add(delta_millis);
    }
}

pub fn publish_active_request_progress(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    progress: ActiveRequestProgress,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        // Once request progress arrives, any mid-request lazy Neural Engine
        // compilation banner has finished.
        worker_health_snapshot.model_load_in_flight = None;
        sync_prefill_vision_compile_pause_for_progress(&mut worker_health_snapshot, &progress);
        worker_health_snapshot.active_request_progress = Some(progress);
        worker_health_snapshot.request_progress_count = worker_health_snapshot
            .request_progress_count
            .wrapping_add(1);
    }
}

fn sync_prefill_vision_compile_pause_for_progress(
    snapshot: &mut WorkerHealthSnapshot,
    next_progress: &ActiveRequestProgress,
) {
    let ActiveRequestProgress::Prefill {
        phase_started_at: next_phase_started_at,
        ..
    } = next_progress
    else {
        reset_prefill_vision_compile_pause(snapshot);
        return;
    };
    let same_prefill_phase = matches!(
        snapshot.active_request_progress,
        Some(ActiveRequestProgress::Prefill {
            phase_started_at: current_phase_started_at,
            ..
        }) if current_phase_started_at == *next_phase_started_at
    );
    if !same_prefill_phase {
        reset_prefill_vision_compile_pause(snapshot);
        if is_vision_compiling(snapshot.neural_engine_vision.as_ref()) {
            snapshot.prefill_vision_compile_paused_since = Some(tokio::time::Instant::now());
        }
    }
}

pub fn clear_active_request_progress(health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.model_load_in_flight = None;
        worker_health_snapshot.active_request_progress = None;
        reset_prefill_vision_compile_pause(&mut worker_health_snapshot);
        // Every way a request ends clears its progress here, so its running
        // work leaves the session averages with it; a completed request was
        // already folded in, which dropped its running work first.
        worker_health_snapshot
            .serving_session
            .clear_running_request();
        worker_health_snapshot
            .serving_session
            .neural_engine
            .clear_last_chunk_placement();
    }
}

/// Publishes an engine's report about the loaded model's Neural Engine
/// prefill, its drafter or its custom Metal kernels, which callers route
/// together so their dispatch adds no branch per report.
pub fn publish_engine_status_event(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    engine_status_event: ipc_protocol::WorkerEvent,
) {
    match engine_status_event {
        ipc_protocol::WorkerEvent::NeuralEnginePrefillChanged {
            neural_engine_prefill,
        } => publish_neural_engine_prefill(health_snapshot, Some(neural_engine_prefill)),
        ipc_protocol::WorkerEvent::NeuralEngineVisionChanged {
            neural_engine_vision,
        } => publish_neural_engine_vision(health_snapshot, Some(neural_engine_vision)),
        model_report_event => publish_model_report_event(health_snapshot, model_report_event),
    }
}

/// The drafter's, the custom kernels' and the prompt chunk's reports, split from
/// `publish_engine_status_event` so each dispatch stays small.
fn publish_model_report_event(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    model_report_event: ipc_protocol::WorkerEvent,
) {
    match model_report_event {
        ipc_protocol::WorkerEvent::DraftModelChanged { draft_model } => {
            publish_draft_model(health_snapshot, Some(draft_model));
        }
        ipc_protocol::WorkerEvent::CustomMetalKernelsChanged {
            custom_metal_kernels,
        } => publish_custom_metal_kernels(health_snapshot, Some(custom_metal_kernels)),
        ipc_protocol::WorkerEvent::PromptProcessingChunkChanged {
            prompt_processing_chunk,
        } => publish_prompt_processing_chunk(health_snapshot, Some(prompt_processing_chunk)),
        ipc_protocol::WorkerEvent::ParallelSlotsChanged { parallel_slots } => {
            publish_parallel_slots(health_snapshot, Some(parallel_slots));
        }
        _ => {}
    }
}

/// Keeps the last reply's drafting figures and adds them to the session's.
pub fn record_reply_drafting(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    reply_drafting: Option<ipc_protocol::RequestDraftingStatistics>,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        if let Some(reply_drafting) = reply_drafting.as_ref() {
            worker_health_snapshot
                .session_drafting
                .accumulate(reply_drafting);
        }
        worker_health_snapshot.last_reply_drafting = reply_drafting;
    }
}

/// Keeps the most MLX memory the last finished reply had in use. MLX's own
/// peak counter starts again at every memory check the engine makes, so it
/// is not a reply's figure; this is the highest of every reading the engine
/// sent while the reply was read and written (issue #2582).
pub fn record_reply_peak_mlx_memory(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    reply_peak_mlx_memory_bytes: Option<u64>,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.last_reply_peak_mlx_memory_bytes = reply_peak_mlx_memory_bytes;
    }
}

pub fn publish_custom_metal_kernels(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    custom_metal_kernels: Option<ipc_protocol::CustomMetalKernelReport>,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.custom_metal_kernels = custom_metal_kernels;
    }
}

pub fn publish_prompt_processing_chunk(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    prompt_processing_chunk: Option<ipc_protocol::PromptProcessingChunkReport>,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.prompt_processing_chunk = prompt_processing_chunk;
    }
}

pub fn publish_parallel_slots(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    parallel_slots: Option<ipc_protocol::ParallelSlotsStatus>,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.parallel_slots = parallel_slots;
    }
}

pub fn publish_draft_model(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    draft_model: Option<ipc_protocol::DraftModelStatus>,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.draft_model = draft_model;
    }
}

pub fn publish_neural_engine_prefill(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    neural_engine_prefill: Option<ipc_protocol::NeuralEnginePrefillStatus>,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot
            .serving_session
            .neural_engine
            .note_prefill_status(neural_engine_prefill.as_ref());
        worker_health_snapshot.neural_engine_prefill = neural_engine_prefill;
    }
}

pub fn publish_neural_engine_vision(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    neural_engine_vision: Option<ipc_protocol::NeuralEngineVisionStatus>,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        if matches!(
            worker_health_snapshot.active_request_progress,
            Some(ActiveRequestProgress::Prefill { .. })
        ) {
            if is_vision_compiling(neural_engine_vision.as_ref()) {
                if worker_health_snapshot
                    .prefill_vision_compile_paused_since
                    .is_none()
                {
                    worker_health_snapshot.prefill_vision_compile_paused_since =
                        Some(tokio::time::Instant::now());
                }
            } else {
                close_prefill_vision_compile_pause(
                    &mut worker_health_snapshot,
                    tokio::time::Instant::now(),
                );
            }
        } else {
            reset_prefill_vision_compile_pause(&mut worker_health_snapshot);
        }
        worker_health_snapshot.neural_engine_vision = neural_engine_vision;
    }
}

pub fn record_neural_engine_chunk(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    report: ipc_protocol::NeuralEngineChunkReport,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot
            .serving_session
            .neural_engine
            .record_chunk(report);
    }
}

pub fn publish_model_load_in_flight(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    model_load_in_flight: Option<ipc_protocol::ModelLoadInFlight>,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        crate::problem_reports::record_model_load_start(
            worker_health_snapshot.model_load_in_flight.is_some(),
            model_load_in_flight.is_some(),
        );
        worker_health_snapshot.model_load_in_flight = model_load_in_flight;
    }
}

pub fn publish_expert_memory_mode(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    expert_memory_mode: ExpertMemoryMode,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.expert_memory_mode = Some(expert_memory_mode);
        worker_health_snapshot
            .expert_streaming_observatory
            .record_mode_change(expert_memory_mode, unix_millis_now());
    }
}

/// Current wall-clock in Unix milliseconds; the zero fallback only occurs
/// before the epoch, which no serving host exhibits.
fn unix_millis_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since_unix_epoch| since_unix_epoch.as_millis() as u64)
}

pub fn publish_expert_residency(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    expert_residency: ExpertResidencySnapshot,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.expert_residency = Some(expert_residency);
    }
}

/// Converts and publishes the latest worker-owned expert topology snapshot.
pub fn publish_worker_expert_residency(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    expert_residency: WorkerExpertResidencySnapshot,
) {
    publish_expert_residency(
        health_snapshot,
        ExpertResidencySnapshot::from(expert_residency),
    );
}

pub fn publish_astro_ssd_prompt_cache_stats(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    astro_ssd_prompt_cache_stats: WorkerEvent,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.astro_ssd_prompt_cache_stats = Some(astro_ssd_prompt_cache_stats);
    }
}

pub fn publish_expert_streaming_stats(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    expert_streaming_stats_event: WorkerEvent,
) {
    let Some(worker_expert_streaming_stats) =
        super::expert_streaming::expert_streaming_stats_from_event(&expert_streaming_stats_event)
    else {
        return;
    };
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        tracing::info!(
            had_latest_stats = worker_health_snapshot
                .expert_streaming_observatory
                .latest_stats
                .is_some(),
            accumulated_prompt_tokens = worker_health_snapshot
                .expert_streaming_observatory
                .accumulated_prompt_token_count,
            snapshot_ptr = Arc::as_ptr(health_snapshot) as usize,
            "expert streaming stats recording"
        );
        worker_health_snapshot
            .expert_streaming_observatory
            .record_stats(worker_expert_streaming_stats, unix_millis_now());
    }
}

pub fn publish_latest_mlx_memory_snapshot(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    mlx_memory_snapshot: WorkerMlxMemorySnapshot,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.latest_mlx_memory_snapshot = Some(mlx_memory_snapshot);
    }
}

pub fn clear_latest_mlx_memory_snapshot(health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.latest_mlx_memory_snapshot = None;
    }
}

pub fn publish_pending_astro_ssd_prompt_cache_clear(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    pending_astro_ssd_prompt_cache_clear: Option<PendingAstroSsdPromptCacheClear>,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.pending_astro_ssd_prompt_cache_clear =
            pending_astro_ssd_prompt_cache_clear;
    }
}

pub fn publish_mlx_memory_limit_changed(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    effective_mlx_memory_ceiling_bytes: u64,
    minimum_mlx_memory_ceiling_bytes: u64,
    expert_memory_mode: ExpertMemoryMode,
    mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
    expert_residency: Option<WorkerExpertResidencySnapshot>,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.mlx_memory_ceiling_bytes = effective_mlx_memory_ceiling_bytes;
        worker_health_snapshot.minimum_mlx_memory_ceiling_bytes = minimum_mlx_memory_ceiling_bytes;
        if let Some(configuration_generation) = worker_health_snapshot
            .pending_configuration_generation
            .take()
            && let Some(worker_configuration) = worker_health_snapshot
                .worker_runtime_feature_configuration
                .as_mut()
        {
            worker_configuration.configuration_generation = configuration_generation;
        }
        worker_health_snapshot.mlx_memory_limit_error = None;
        worker_health_snapshot.expert_memory_mode = worker_health_snapshot
            .ready_model_id
            .as_ref()
            .map(|_| expert_memory_mode);
        worker_health_snapshot.latest_mlx_memory_snapshot = mlx_memory_snapshot;
        if let Some(expert_residency) = expert_residency {
            worker_health_snapshot.expert_residency = Some(expert_residency.into());
        }
    }
}

pub fn publish_mlx_memory_limit_rejection(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    minimum_mlx_memory_ceiling_bytes: u64,
    reason: String,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.minimum_mlx_memory_ceiling_bytes = minimum_mlx_memory_ceiling_bytes;
        worker_health_snapshot.pending_configuration_generation = None;
        worker_health_snapshot.mlx_memory_limit_error = Some(reason);
    }
}

pub fn record_serving_session(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    completed_request_work: crate::serving::serving_session_snapshot::CompletedRequestWork,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot.last_reply_generation_tok_per_second =
            completed_request_work.generation_tok_per_second();
        worker_health_snapshot
            .serving_session
            .record_completed_request(completed_request_work);
    }
}

/// The running request's prompt work so far, for the session's reading speed.
pub fn record_running_prefill(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    computed_token_count: u32,
    elapsed_millis: u64,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot
            .serving_session
            .record_running_prefill(computed_token_count, elapsed_millis);
    }
}

/// The running request's reply so far, for the session's writing speed.
pub fn record_running_generation(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    generated_token_count: u32,
    elapsed_millis: u64,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot
            .serving_session
            .record_running_generation(generated_token_count, elapsed_millis);
    }
}

pub fn record_prompt_work_reuse(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    prompt_work_reuse: WorkerPromptWorkReuse,
) {
    if let Ok(mut worker_health_snapshot) = health_snapshot.write() {
        worker_health_snapshot
            .serving_session
            .record_prompt_work_reuse(prompt_work_reuse);
    }
}
