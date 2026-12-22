//! What chat and image admission both need when they start a request: the
//! channel that answers the caller, startup runtime settling, IPC dispatch
//! classification, post-start acknowledgement with disconnect cancellation,
//! the published model and configuration the swap decision reads, and
//! containment of a worker that failed while the request was starting.
//!
//! Neither admission owns these, so neither imports the other. The bounded
//! model-swap wait they also share lives with the swap itself in
//! `process::model_swap`.

use std::sync::{Arc, RwLock};
use std::time::Duration;

use ipc_protocol::ProtocolError;

use crate::worker::health::{clear_active_request_progress, publish_activity};
use crate::worker::loop_types::WorkerLoopState;
use crate::worker::process::containment::{cancel_active_generation, contain_worker_failure};
use crate::worker::process::startup_runtime::wait_for_startup_runtime_configuration;
use crate::{GenerationStartError, WorkerActivity, WorkerControlError, WorkerHealthSnapshot};

/// Answers the caller of a generation: `Ok` once it runs, or why it did not start.
pub(in crate::worker) type GenerationStartSender =
    tokio::sync::oneshot::Sender<Result<(), GenerationStartError>>;

/// What dispatching a start command to the worker process produced.
pub(in crate::worker) enum WorkerStartDispatchOutcome {
    Started,
    Rejected(GenerationStartError),
    Failed(WorkerControlError),
}

/// Maps a worker start-command IPC result to `Started`, `Rejected(RequestTooLarge)`,
/// or `Failed` for worker containment.
pub(in crate::worker) fn classify_worker_start_dispatch(
    dispatch_result: Result<(), WorkerControlError>,
) -> WorkerStartDispatchOutcome {
    match dispatch_result {
        Ok(()) => WorkerStartDispatchOutcome::Started,
        Err(WorkerControlError::Protocol(ProtocolError::OutgoingMessageTooLarge {
            actual_message_bytes,
            maximum_message_bytes,
        })) => WorkerStartDispatchOutcome::Rejected(GenerationStartError::RequestTooLarge {
            actual_ipc_message_bytes: actual_message_bytes,
            maximum_ipc_message_bytes: maximum_message_bytes,
        }),
        Err(start_error) => WorkerStartDispatchOutcome::Failed(start_error),
    }
}

/// Answers `start_sender` and contains any worker failure when a start command
/// did not launch on the worker, or hands `start_sender` back when running.
pub(in crate::worker) async fn settle_worker_start_dispatch(
    worker_loop_state: &mut WorkerLoopState<'_>,
    dispatch_outcome: WorkerStartDispatchOutcome,
    start_sender: GenerationStartSender,
) -> Option<GenerationStartSender> {
    match dispatch_outcome {
        WorkerStartDispatchOutcome::Started => Some(start_sender),
        WorkerStartDispatchOutcome::Rejected(start_failure) => {
            let _send_outcome = start_sender.send(Err(start_failure));
            None
        }
        WorkerStartDispatchOutcome::Failed(start_error) => {
            let _send_outcome = start_sender.send(Err(GenerationStartError::WorkerUnavailable));
            contain_failed_worker(worker_loop_state, start_error).await;
            None
        }
    }
}

/// Refuses with `CapacityUnavailable` if the loop already owns an active request.
pub(in crate::worker) fn reject_if_request_already_active(
    worker_loop_state: &WorkerLoopState<'_>,
    start_sender: GenerationStartSender,
    command_name: &'static str,
) -> Option<GenerationStartSender> {
    if worker_loop_state.active_request.is_some() {
        let _send_outcome = start_sender.send(Err(GenerationStartError::CapacityUnavailable));
        tracing::error!(
            command = command_name,
            "received generation command while another request is active"
        );
        return None;
    }
    Some(start_sender)
}

/// Waits for pending startup runtime configuration on `worker_loop_state`.
pub(in crate::worker) async fn wait_for_loop_startup_runtime_configuration(
    worker_loop_state: &mut WorkerLoopState<'_>,
) -> Result<(), WorkerControlError> {
    wait_for_startup_runtime_configuration(
        worker_loop_state.worker_process,
        worker_loop_state.health_snapshot,
        worker_loop_state.is_ready,
        worker_loop_state.model_load_deadline,
        worker_loop_state.active_request,
        worker_loop_state.performance_log,
        worker_loop_state.completion_log,
        worker_loop_state.model_load_timeout,
    )
    .await
}

/// Publishes `activity` for a newly activated request and notifies `start_sender`,
/// cancelling the active request immediately if the caller already hung up.
pub(in crate::worker) async fn acknowledge_started_request_or_cancel(
    worker_loop_state: &mut WorkerLoopState<'_>,
    activity: WorkerActivity,
    start_sender: GenerationStartSender,
    cancellation_acknowledgement_timeout: Duration,
) {
    clear_active_request_progress(worker_loop_state.health_snapshot);
    publish_activity(worker_loop_state.health_snapshot, activity);
    if start_sender.send(Ok(())).is_err() {
        cancel_active_generation(
            worker_loop_state.worker_process,
            worker_loop_state.health_snapshot,
            worker_loop_state.active_request,
            cancellation_acknowledgement_timeout,
            worker_loop_state.model_load_timeout,
            worker_loop_state.is_ready,
        )
        .await;
    }
}

/// Contains a worker that failed while a request was starting, and marks the
/// loop not ready so no further request is admitted to it.
pub(in crate::worker) async fn contain_failed_worker(
    worker_loop_state: &mut WorkerLoopState<'_>,
    worker_failure: WorkerControlError,
) {
    contain_worker_failure(
        worker_loop_state.worker_process,
        worker_loop_state.health_snapshot,
        worker_loop_state.active_request,
        worker_failure,
    )
    .await;
    *worker_loop_state.is_ready = false;
}

/// The model the worker last published as ready, if any.
pub(in crate::worker) fn loaded_model_id(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
) -> Option<String> {
    health_snapshot
        .read()
        .ok()
        .and_then(|snapshot| snapshot.ready_model_id.clone())
}

/// The configuration generation the worker last acknowledged, if any. A model
/// swap's wait compares the worker's next acknowledgement against it.
pub(in crate::worker) fn published_configuration_generation(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
) -> Option<String> {
    health_snapshot.read().ok().and_then(|snapshot| {
        snapshot
            .worker_runtime_feature_configuration
            .as_ref()
            .map(|configuration| configuration.configuration_generation.clone())
    })
}

#[cfg(test)]
#[path = "request_start_tests.rs"]
mod request_start_tests;
