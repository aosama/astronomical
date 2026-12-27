//! Exclusive worker-loop execution for Qwen4 Layer-1 PLE N-gram GPU jobs.
//!
//! Unloads any resident MLX model before running so Qwen4's ~21 GB language weights
//! never double-load Unified Memory, forwards streaming progress frames while bumping
//! `request_progress_count`, and replaces the worker afterwards so macOS reclaims
//! 100% of the wired Metal allocator pool when the job finishes.

use std::time::Duration;

use ipc_protocol::{RequestId, WorkerEvent};
use ngram_database_contract::{NgramWorkerJob, NgramWorkerOutcome};
use tokio::sync::{OwnedSemaphorePermit, mpsc};
use tokio::time::timeout;

use crate::GenerationStartError;
use crate::worker::command_arms::reject_unavailable_worker;
use crate::worker::event_handler::{
    HealthEventDispatch, HealthPublicationRequestContext, try_apply_health_publication_event,
};
use crate::worker::idle_model_unload::{
    ModelUnloadCause, is_loaded_model_pure_neural_engine, unload_loaded_model,
};
use crate::worker::loop_types::{WorkerLoopCommand, WorkerLoopRuntime};

/// Maximum silence between two progress/completion events from an active N-gram job.
const NGRAM_PROGRESS_STALL_TIMEOUT: Duration = Duration::from_secs(300);

/// Streamed items delivered from the worker loop to a REST or Unix IPC N-gram caller.
#[derive(Clone, Debug)]
pub enum NgramJobStreamItem {
    Progress(String),
    Completed {
        outcome: NgramWorkerOutcome,
        elapsed_millis: u64,
    },
    Failed(String),
    Rejected(GenerationStartError),
}

pub(in crate::worker) async fn handle_ngram_database_command(
    runtime: &mut WorkerLoopRuntime,
    is_worker_running: bool,
    routed_command: WorkerLoopCommand,
) {
    let WorkerLoopCommand::NgramDatabase {
        active_generation_permit,
        request_id,
        job,
        stream_sender,
    } = routed_command
    else {
        return;
    };
    let _held_exclusive_permit: OwnedSemaphorePermit = active_generation_permit;
    if reject_unavailable_worker(runtime.is_ready, is_worker_running) {
        let _ = stream_sender
            .send(NgramJobStreamItem::Rejected(
                GenerationStartError::WorkerUnavailable,
            ))
            .await;
        return;
    }
    let has_catalog_mlx_model = should_unload_catalog_mlx_model(runtime);
    if has_catalog_mlx_model && !unload_loaded_model(runtime, ModelUnloadCause::Requested).await {
        let _ = stream_sender
            .send(NgramJobStreamItem::Rejected(
                GenerationStartError::WorkerUnavailable,
            ))
            .await;
        return;
    }
    let job_model_in_catalog = runtime.model_policy_catalog.contains_key(&job.model_id);
    execute_and_stream_ngram_job(runtime, request_id, job, &stream_sender).await;
    if job_model_in_catalog && runtime.worker_process.process_id().is_some() {
        let _ = unload_loaded_model(runtime, ModelUnloadCause::Requested).await;
    }
}

fn should_unload_catalog_mlx_model(runtime: &WorkerLoopRuntime) -> bool {
    let Ok(snapshot) = runtime.health_snapshot.read() else {
        return false;
    };
    let Some(ready_id) = snapshot.ready_model_id.as_deref() else {
        return false;
    };
    runtime.model_policy_catalog.contains_key(ready_id)
        && !is_loaded_model_pure_neural_engine(Some(ready_id), &runtime.model_policy_catalog)
}

async fn execute_and_stream_ngram_job(
    runtime: &mut WorkerLoopRuntime,
    request_id: RequestId,
    job: NgramWorkerJob,
    stream_sender: &mpsc::Sender<NgramJobStreamItem>,
) {
    if let Err(send_error) = runtime
        .worker_process
        .run_ngram_database(request_id, job)
        .await
    {
        runtime.contain_failure_and_mark_unready(send_error).await;
        let _ = stream_sender
            .send(NgramJobStreamItem::Rejected(
                GenerationStartError::WorkerUnavailable,
            ))
            .await;
        return;
    }
    loop {
        let next_event = timeout(
            NGRAM_PROGRESS_STALL_TIMEOUT,
            runtime.worker_process.next_event(),
        )
        .await;
        let worker_event = match next_event {
            Ok(Ok(Some(event))) => event,
            Ok(Ok(None)) => {
                runtime
                    .contain_failure_and_mark_unready(
                        crate::WorkerControlError::WorkerEventStreamClosed,
                    )
                    .await;
                let _ = stream_sender
                    .send(NgramJobStreamItem::Failed(
                        "worker closed event stream during N-gram job".to_owned(),
                    ))
                    .await;
                return;
            }
            Ok(Err(control_error)) => {
                runtime
                    .contain_failure_and_mark_unready(control_error)
                    .await;
                let _ = stream_sender
                    .send(NgramJobStreamItem::Failed(
                        "worker exited during N-gram job".to_owned(),
                    ))
                    .await;
                return;
            }
            Err(_) => {
                runtime
                    .contain_failure_and_mark_unready(
                        crate::WorkerControlError::WorkerProtocolViolation {
                            description: "N-gram job stalled without progress",
                        },
                    )
                    .await;
                let _ = stream_sender
                    .send(NgramJobStreamItem::Failed(
                        "N-gram job timed out without progress".to_owned(),
                    ))
                    .await;
                return;
            }
        };
        if consume_ngram_worker_event(runtime, request_id, worker_event, stream_sender).await {
            return;
        }
    }
}

async fn consume_ngram_worker_event(
    runtime: &mut WorkerLoopRuntime,
    expected_id: RequestId,
    worker_event: WorkerEvent,
    stream_sender: &mpsc::Sender<NgramJobStreamItem>,
) -> bool {
    match worker_event {
        WorkerEvent::NgramDatabaseProgress {
            request_id,
            message,
        } if request_id == expected_id => {
            if let Ok(mut snapshot) = runtime.health_snapshot.write() {
                snapshot.request_progress_count = snapshot.request_progress_count.wrapping_add(1);
            }
            let _ = stream_sender
                .send(NgramJobStreamItem::Progress(message))
                .await;
            false
        }
        WorkerEvent::NgramDatabaseCompleted {
            request_id,
            outcome,
            elapsed_millis,
        } if request_id == expected_id => {
            let _ = stream_sender
                .send(NgramJobStreamItem::Completed {
                    outcome: *outcome,
                    elapsed_millis,
                })
                .await;
            true
        }
        WorkerEvent::NgramDatabaseFailed { request_id, reason } if request_id == expected_id => {
            let _ = stream_sender.send(NgramJobStreamItem::Failed(reason)).await;
            true
        }
        other => {
            let _ = try_apply_health_publication_event(
                other,
                &runtime.health_snapshot,
                HealthPublicationRequestContext::Idle,
            );
            let _ = HealthEventDispatch::Applied;
            false
        }
    }
}
