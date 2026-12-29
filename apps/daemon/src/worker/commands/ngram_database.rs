//! Exclusive worker-loop execution for Qwen4 Layer-1 PLE N-gram GPU jobs.
//!
//! Unloads any resident MLX model before running so Qwen4's ~21 GB language weights
//! never double-load Unified Memory, publishes live `WorkerActivity::NgramDatabase`
//! progress onto `/v1/status`, handles cooperative cancellation on caller disconnect
//! or `CancelActiveRequest`, and replaces the worker afterwards so macOS reclaims
//! 100% of the wired Metal allocator pool when the job finishes.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use ipc_protocol::{RequestId, WorkerEvent, WorkerMlxMemorySnapshot};
use ngram_database_contract::{
    NgramWorkerJob, NgramWorkerOutcome, extract_bracketed_progress_percent,
};
use tokio::sync::{Notify, OwnedSemaphorePermit, mpsc};
use tokio::time::{Instant, timeout};

use crate::worker::command_arms::reject_unavailable_worker;
use crate::worker::event_handler::{
    HealthEventDispatch, HealthPublicationRequestContext, try_apply_health_publication_event,
};
use crate::worker::idle_model_unload::{
    ModelUnloadCause, is_loaded_model_pure_neural_engine, unload_loaded_model,
};
use crate::worker::loop_types::{WorkerLoopCommand, WorkerLoopRuntime};
use crate::{
    ActiveRequestProgress, GenerationStartError, WorkerActivity, WorkerControlError,
    WorkerHealthSnapshot,
};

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

/// Out-of-band cancellation trigger shared between `WorkerHandle::cancel_active_request`
/// and the currently running N-gram worker-loop handler.
#[derive(Default)]
pub(crate) struct NgramCancelSignal {
    is_active: AtomicBool,
    is_cancelled: AtomicBool,
    notify: Notify,
}

impl NgramCancelSignal {
    pub(crate) fn arm(&self) {
        self.is_cancelled.store(false, Ordering::SeqCst);
        self.is_active.store(true, Ordering::SeqCst);
    }

    pub(crate) fn disarm(&self) {
        self.is_active.store(false, Ordering::SeqCst);
        self.is_cancelled.store(false, Ordering::SeqCst);
    }

    /// Triggers cancellation when an N-gram job is actively running, returning `true` if armed.
    pub(crate) fn trigger_if_active(&self) -> bool {
        if !self.is_active.load(Ordering::SeqCst) {
            return false;
        }
        self.is_cancelled.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
        true
    }

    /// Resolves once [`Self::trigger_if_active`] has been called for the armed job.
    pub(crate) async fn wait_cancelled(&self) {
        let notified = self.notify.notified();
        if self.is_cancelled.load(Ordering::SeqCst) {
            return;
        }
        notified.await;
    }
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
    let operation_label = job.operation.status_operation_label();
    publish_ngram_activity_started(&runtime.health_snapshot, &job.model_id, operation_label);
    runtime.active_ngram_cancel.arm();
    execute_and_stream_ngram_job(runtime, request_id, job, &stream_sender).await;
    runtime.active_ngram_cancel.disarm();
    clear_ngram_activity(&runtime.health_snapshot);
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
    let cancel_signal = Arc::clone(&runtime.active_ngram_cancel);
    loop {
        let worker_event = tokio::select! {
            biased;
            () = stream_sender.closed() => {
                cancel_in_flight_ngram_job(runtime, request_id, stream_sender).await;
                return;
            }
            () = cancel_signal.wait_cancelled() => {
                cancel_in_flight_ngram_job(runtime, request_id, stream_sender).await;
                return;
            }
            next_event = timeout(NGRAM_PROGRESS_STALL_TIMEOUT, runtime.worker_process.next_event()) => {
                match resolve_next_ngram_event(runtime, next_event, stream_sender).await {
                    Some(event) => event,
                    None => return,
                }
            }
        };
        if consume_ngram_worker_event(runtime, request_id, worker_event, stream_sender).await {
            return;
        }
    }
}

async fn resolve_next_ngram_event(
    runtime: &mut WorkerLoopRuntime,
    next_event: Result<
        Result<Option<WorkerEvent>, WorkerControlError>,
        tokio::time::error::Elapsed,
    >,
    stream_sender: &mpsc::Sender<NgramJobStreamItem>,
) -> Option<WorkerEvent> {
    match next_event {
        Ok(Ok(Some(event))) => Some(event),
        Ok(Ok(None)) => {
            runtime
                .contain_failure_and_mark_unready(WorkerControlError::WorkerEventStreamClosed)
                .await;
            let _ = stream_sender
                .send(NgramJobStreamItem::Failed(
                    "worker closed event stream during N-gram job".to_owned(),
                ))
                .await;
            None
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
            None
        }
        Err(_) => {
            runtime
                .contain_failure_and_mark_unready(WorkerControlError::WorkerProtocolViolation {
                    description: "N-gram job stalled without progress",
                })
                .await;
            let _ = stream_sender
                .send(NgramJobStreamItem::Failed(
                    "N-gram job timed out without progress".to_owned(),
                ))
                .await;
            None
        }
    }
}

async fn cancel_in_flight_ngram_job(
    runtime: &mut WorkerLoopRuntime,
    request_id: RequestId,
    stream_sender: &mpsc::Sender<NgramJobStreamItem>,
) {
    update_ngram_activity_progress(
        &runtime.health_snapshot,
        "Cancelling N-gram operation…",
        None,
    );
    if let Err(send_error) = runtime.worker_process.cancel_generation(request_id).await {
        runtime.contain_failure_and_mark_unready(send_error).await;
        let _ = stream_sender
            .send(NgramJobStreamItem::Failed(
                "N-gram operation cancelled".to_owned(),
            ))
            .await;
        return;
    }
    let deadline = Instant::now() + runtime.cancellation_acknowledgement_timeout;
    let acknowledged = wait_for_ngram_cancel_acknowledgement(runtime, request_id, deadline).await;
    if !acknowledged {
        runtime
            .contain_failure_and_mark_unready(WorkerControlError::WorkerProtocolViolation {
                description: "worker did not acknowledge N-gram cancellation before deadline",
            })
            .await;
    }
    let _ = stream_sender
        .send(NgramJobStreamItem::Failed(
            "N-gram operation cancelled".to_owned(),
        ))
        .await;
}

async fn wait_for_ngram_cancel_acknowledgement(
    runtime: &mut WorkerLoopRuntime,
    expected_id: RequestId,
    deadline: Instant,
) -> bool {
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return false;
        }
        match timeout(remaining, runtime.worker_process.next_event()).await {
            Ok(Ok(Some(
                WorkerEvent::NgramDatabaseFailed { request_id, .. }
                | WorkerEvent::NgramDatabaseCompleted { request_id, .. },
            ))) if request_id == expected_id => return true,
            Ok(Ok(Some(WorkerEvent::NgramDatabaseProgress { request_id, .. })))
                if request_id == expected_id => {}
            Ok(Ok(Some(other))) => {
                let _ = try_apply_health_publication_event(
                    other,
                    &runtime.health_snapshot,
                    HealthPublicationRequestContext::Idle,
                );
            }
            _ => return false,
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
            mlx_memory_snapshot,
        } if request_id == expected_id => {
            update_ngram_activity_progress(&runtime.health_snapshot, &message, mlx_memory_snapshot);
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

fn publish_ngram_activity_started(
    health_snapshot: &RwLock<WorkerHealthSnapshot>,
    model_id: &str,
    operation_label: &'static str,
) {
    if let Ok(mut snapshot) = health_snapshot.write() {
        snapshot.activity = WorkerActivity::NgramDatabase;
        snapshot.active_request_progress = Some(ActiveRequestProgress::NgramDatabase {
            model_id: model_id.to_owned(),
            operation_label,
            detail: format!("{operation_label}…"),
            started_at: Instant::now(),
            completed_percent: None,
        });
    }
}

fn update_ngram_activity_progress(
    health_snapshot: &RwLock<WorkerHealthSnapshot>,
    progress_line: &str,
    mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
) {
    let trimmed = progress_line.trim();
    if let Ok(mut snapshot) = health_snapshot.write() {
        snapshot.request_progress_count = snapshot.request_progress_count.wrapping_add(1);
        if let Some(ActiveRequestProgress::NgramDatabase {
            detail,
            completed_percent,
            ..
        }) = snapshot.active_request_progress.as_mut()
        {
            if !trimmed.is_empty() {
                *detail = trimmed.to_owned();
            }
            if let Some(parsed_percent) = extract_bracketed_progress_percent(trimmed) {
                *completed_percent = Some(parsed_percent);
            }
        }
        if let Some(mlx_memory_snapshot) = mlx_memory_snapshot {
            snapshot.latest_mlx_memory_snapshot = Some(mlx_memory_snapshot);
        }
    }
}

fn clear_ngram_activity(health_snapshot: &RwLock<WorkerHealthSnapshot>) {
    if let Ok(mut snapshot) = health_snapshot.write() {
        if snapshot.activity == WorkerActivity::NgramDatabase {
            snapshot.activity = WorkerActivity::Idle;
        }
        if matches!(
            snapshot.active_request_progress,
            Some(ActiveRequestProgress::NgramDatabase { .. })
        ) {
            snapshot.active_request_progress = None;
        }
        snapshot.latest_mlx_memory_snapshot = None;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::RwLock;

    use ngram_database_contract::extract_bracketed_progress_percent;

    use super::{
        NgramCancelSignal, clear_ngram_activity, publish_ngram_activity_started,
        update_ngram_activity_progress,
    };
    use crate::{ActiveRequestProgress, WorkerActivity, WorkerHealthSnapshot, WorkerHealthStatus};

    #[test]
    fn should_extract_progress_percentage_from_bracketed_worker_headers_and_ignore_plain_text() {
        assert_eq!(
            extract_bracketed_progress_percent("[shards 42%] Mapped shard"),
            Some(42)
        );
        assert_eq!(
            extract_bracketed_progress_percent("[compile 100% 4bit-STE] done"),
            Some(100)
        );
        assert_eq!(
            extract_bracketed_progress_percent("[sync 150%] clamped"),
            Some(100)
        );
        assert_eq!(
            extract_bracketed_progress_percent("[refine] Group 1/3: polishing"),
            None
        );
        assert_eq!(extract_bracketed_progress_percent("plain status 50%"), None);
    }

    #[test]
    fn should_publish_update_and_clear_live_ngram_activity_on_health_snapshot() {
        let snapshot = RwLock::new(WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Ready));
        publish_ngram_activity_started(&snapshot, "Qwen4-Custom", "Refining N-gram facts");
        {
            let guard = snapshot.read().expect("read snapshot");
            assert_eq!(guard.activity, WorkerActivity::NgramDatabase);
            assert!(matches!(
                guard.active_request_progress,
                Some(ActiveRequestProgress::NgramDatabase {
                    ref model_id,
                    operation_label: "Refining N-gram facts",
                    completed_percent: None,
                    ..
                }) if model_id == "Qwen4-Custom"
            ));
        }
        let ngram_memory_snapshot = ipc_protocol::WorkerMlxMemorySnapshot {
            source: ipc_protocol::MlxMemorySnapshotSource::NgramDatabase,
            active_memory_bytes: 22_500_000_000,
            mlx_buffer_cache_bytes: 64_000_000,
            peak_memory_bytes: 23_000_000_000,
            expert_payload_bytes: 0,
            model_core_payload_bytes: 22_500_000_000,
            context_state_payload_bytes: 0,
            memory_ceiling_utilization: None,
            memory_ledger: None,
        };
        update_ngram_activity_progress(
            &snapshot,
            "[compile 65% 4bit-STE] Step 4/6",
            Some(ngram_memory_snapshot),
        );
        {
            let guard = snapshot.read().expect("read snapshot");
            assert_eq!(guard.request_progress_count, 1);
            assert_eq!(
                guard.latest_mlx_memory_snapshot,
                Some(ngram_memory_snapshot)
            );
            assert!(matches!(
                guard.active_request_progress,
                Some(ActiveRequestProgress::NgramDatabase {
                    ref detail,
                    completed_percent: Some(65),
                    ..
                }) if detail == "[compile 65% 4bit-STE] Step 4/6"
            ));
        }
        clear_ngram_activity(&snapshot);
        let guard = snapshot.read().expect("read snapshot");
        assert_eq!(guard.activity, WorkerActivity::Idle);
        assert!(guard.active_request_progress.is_none());
        assert!(guard.latest_mlx_memory_snapshot.is_none());
    }

    #[tokio::test]
    async fn should_trigger_and_resolve_ngram_cancel_signal_only_while_armed() {
        let signal = NgramCancelSignal::default();
        assert!(!signal.trigger_if_active());
        signal.arm();
        assert!(signal.trigger_if_active());
        tokio::time::timeout(
            std::time::Duration::from_millis(200),
            signal.wait_cancelled(),
        )
        .await
        .expect("already-triggered cancel signal must resolve immediately");
        signal.disarm();
        assert!(!signal.trigger_if_active());
    }
}
