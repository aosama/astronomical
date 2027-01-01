//! Correlates embeddings events and releases shared ownership only after cleanup.

use std::sync::{Arc, RwLock};

use ipc_protocol::WorkerEvent;

use crate::{
    WorkerControlError, WorkerHealthSnapshot, worker::event_handler::protocol_violation,
    worker::loop_types::ActiveWorkerRequest,
    worker::single_shot_event::complete_single_shot_request_health,
};

pub(in crate::worker) fn handle_worker_embeddings_event(
    worker_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    active_worker_request: &mut Option<ActiveWorkerRequest>,
) -> Result<(), WorkerControlError> {
    match worker_event {
        WorkerEvent::EmbeddingsCompleted {
            request_id,
            embeddings,
            input_token_counts,
            elapsed_millis,
        } => {
            let active_embeddings = matching_active_embeddings(active_worker_request, request_id)?;
            if embeddings.len() != input_token_counts.len() || embeddings.iter().any(Vec::is_empty)
            {
                return Err(protocol_violation("invalid completed embeddings result"));
            }
            active_embeddings.record_terminal_outcome(
                Ok(crate::EmbeddingsOutput {
                    embeddings,
                    input_token_counts,
                    elapsed_millis,
                }),
                "invalid completed embeddings result",
            )
        }
        WorkerEvent::EmbeddingsFailed { request_id, reason } => {
            matching_active_embeddings(active_worker_request, request_id)?
                .record_terminal_outcome(Err(reason), "duplicate embeddings terminal outcome")
        }
        WorkerEvent::EmbeddingsFinalized {
            request_id,
            mlx_memory_snapshot,
            ..
        } => {
            let active_embeddings = matching_active_embeddings(active_worker_request, request_id)?;
            let Some(terminal_outcome) = active_embeddings.terminal_outcome.take() else {
                return Err(protocol_violation(
                    "embeddings finalized before any terminal outcome",
                ));
            };
            let result_sender = active_embeddings.result_sender.clone();
            *active_worker_request = None;
            let _send_outcome = result_sender
                .try_send(terminal_outcome.map_err(crate::EmbeddingsExecutionError::WorkerFailure));
            complete_single_shot_request_health(health_snapshot, mlx_memory_snapshot)
        }
        _ => Ok(()),
    }
}

fn matching_active_embeddings(
    active_worker_request: &mut Option<ActiveWorkerRequest>,
    request_id: ipc_protocol::RequestId,
) -> Result<&mut crate::worker::loop_types::ActiveEmbeddingsGeneration, WorkerControlError> {
    let Some(active_request) = active_worker_request else {
        return Err(protocol_violation(
            "received an embeddings event without an active request",
        ));
    };
    if active_request.request_id() != request_id {
        return Err(protocol_violation(
            "embeddings event request identifier mismatch",
        ));
    }
    let Some(active_embeddings) = active_request.embeddings_mut() else {
        return Err(protocol_violation(
            "embeddings events require an active embeddings request",
        ));
    };
    Ok(active_embeddings)
}
