//! Shared worker-health finalization for helper modalities (embeddings,
//! decisions, transcription, speech, and image generation) that own neither
//! MoE experts nor persistent prompt-context state.

use std::sync::{Arc, RwLock};

use ipc_protocol::{MlxMemorySnapshotSource, WorkerMlxMemorySnapshot};

use crate::{
    WorkerControlError, WorkerHealthSnapshot,
    worker::event_handler::protocol_violation,
    worker::health::{
        clear_active_request_progress, publish_activity, publish_latest_mlx_memory_snapshot,
    },
};

/// Resets worker activity and progress to idle and validates + publishes the
/// post-cleanup MLX memory snapshot of a single-shot helper request.
pub(in crate::worker) fn complete_single_shot_request_health(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
) -> Result<(), WorkerControlError> {
    publish_activity(health_snapshot, crate::WorkerActivity::Idle);
    clear_active_request_progress(health_snapshot);
    publish_single_shot_finalized_memory_snapshot(health_snapshot, mlx_memory_snapshot)
}

/// Validates and publishes a finalized MLX memory snapshot for any modality
/// that owns neither MoE experts nor persistent prompt-context state (image
/// generation, embeddings, decisions, speech, and transcription).
pub(in crate::worker) fn publish_non_expert_finalized_memory_snapshot(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    mlx_memory_snapshot: WorkerMlxMemorySnapshot,
    violation_message: &'static str,
) -> Result<(), WorkerControlError> {
    let attributed_memory_bytes = mlx_memory_snapshot
        .expert_payload_bytes
        .saturating_add(mlx_memory_snapshot.model_core_payload_bytes)
        .saturating_add(mlx_memory_snapshot.context_state_payload_bytes);
    let effective_ceiling_bytes = health_snapshot
        .read()
        .ok()
        .map(|snapshot| snapshot.mlx_memory_ceiling_bytes)
        .unwrap_or(0);
    if mlx_memory_snapshot.source != MlxMemorySnapshotSource::Finalized
        || mlx_memory_snapshot.mlx_buffer_cache_bytes != 0
        || mlx_memory_snapshot.active_memory_bytes > mlx_memory_snapshot.peak_memory_bytes
        || attributed_memory_bytes > mlx_memory_snapshot.active_memory_bytes
        || mlx_memory_snapshot.expert_payload_bytes != 0
        || mlx_memory_snapshot.context_state_payload_bytes != 0
        || (effective_ceiling_bytes > 0
            && mlx_memory_snapshot.active_memory_bytes > effective_ceiling_bytes)
    {
        return Err(protocol_violation(violation_message));
    }
    publish_latest_mlx_memory_snapshot(health_snapshot, mlx_memory_snapshot);
    Ok(())
}

/// Publishes the cleanup observation an embedding, decision, speech, or
/// transcription engine captured, so the status the menu paints carries the
/// same unused-headroom split the journeys assert (issue #510). None of these
/// helper engines owns experts or context state, so any nonzero owner there is
/// a protocol violation.
pub(in crate::worker) fn publish_single_shot_finalized_memory_snapshot(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
) -> Result<(), WorkerControlError> {
    let Some(mlx_memory_snapshot) = mlx_memory_snapshot else {
        return Ok(());
    };
    publish_non_expert_finalized_memory_snapshot(
        health_snapshot,
        mlx_memory_snapshot,
        "invalid single-shot finalization MLX memory snapshot",
    )
}
