//! Correlates worker transcription events and releases shared ownership only
//! after cleanup finalization.

use std::sync::{Arc, RwLock};

use ipc_protocol::WorkerEvent;

use crate::worker::event_handler::protocol_violation;
use crate::worker::loop_types::ActiveWorkerRequest;
use crate::worker::single_shot_event::complete_single_shot_request_health;
use crate::{WorkerControlError, WorkerHealthSnapshot};

pub(in crate::worker) fn handle_worker_transcription_event(
    worker_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    active_worker_request: &mut Option<ActiveWorkerRequest>,
) -> Result<(), WorkerControlError> {
    match worker_event {
        WorkerEvent::TranscriptionCompleted {
            request_id,
            text,
            detected_language,
            duration_seconds,
            elapsed_millis,
        } => matching_active_transcription(active_worker_request, request_id)?
            .record_terminal_outcome(
                Ok(crate::TranscriptionOutput {
                    text,
                    detected_language,
                    duration_seconds,
                    elapsed_millis,
                }),
                "duplicate transcription completion",
            ),
        WorkerEvent::TranscriptionFailed { request_id, reason } => {
            matching_active_transcription(active_worker_request, request_id)?
                .record_terminal_outcome(Err(reason), "duplicate transcription terminal outcome")
        }
        WorkerEvent::TranscriptionFinalized {
            request_id,
            mlx_memory_snapshot,
            ..
        } => {
            let active_transcription =
                matching_active_transcription(active_worker_request, request_id)?;
            let Some(terminal_outcome) = active_transcription.terminal_outcome.take() else {
                return Err(protocol_violation(
                    "transcription finalized before any terminal outcome",
                ));
            };
            let result_sender = active_transcription.result_sender.clone();
            *active_worker_request = None;
            let _send_outcome = result_sender.try_send(
                terminal_outcome.map_err(crate::TranscriptionExecutionError::WorkerFailure),
            );
            complete_single_shot_request_health(health_snapshot, mlx_memory_snapshot)
        }
        _ => Ok(()),
    }
}

fn matching_active_transcription(
    active_worker_request: &mut Option<ActiveWorkerRequest>,
    request_id: ipc_protocol::RequestId,
) -> Result<&mut crate::worker::loop_types::ActiveTranscriptionGeneration, WorkerControlError> {
    let Some(active_request) = active_worker_request else {
        return Err(protocol_violation(
            "received a transcription event without an active request",
        ));
    };
    if active_request.request_id() != request_id {
        return Err(protocol_violation(
            "transcription event request identifier mismatch",
        ));
    }
    let Some(active_transcription) = active_request.transcription_mut() else {
        return Err(protocol_violation(
            "transcription events require an active transcription request",
        ));
    };
    Ok(active_transcription)
}
