//! Executes Qwen4 Layer-1 PLE N-gram jobs on a dedicated blocking thread while
//! streaming live progress lines and MLX allocator memory snapshots over the
//! worker IPC event stream and listening for cooperative [`WorkerCommand::Cancel`]
//! signals concurrently.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use ipc_protocol::{
    ProtocolWriter, RequestId, WorkerCommand, WorkerEvent, WorkerMlxMemorySnapshot,
};
use ngram_database_contract::NgramWorkerJob;
use tokio::io::AsyncWrite;
use tokio::sync::mpsc;

use crate::engine_backed_worker::EngineBackedWorker;
use crate::engine_backed_worker::runtime::command_inbox::WorkerCommandInbox;
use crate::engine_backed_worker::support::WorkerRuntimeError;
use crate::engine_backed_worker::worker_engines::WorkerEngines;

struct NgramProgressSample {
    message: String,
    mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
}

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    pub(in crate::engine_backed_worker) async fn serve_ngram_database_command<
        WriteTransport: AsyncWrite + Unpin,
    >(
        &mut self,
        request_id: RequestId,
        job: NgramWorkerJob,
        command_inbox: &mut WorkerCommandInbox,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError> {
        // Release any resident MLX model and co-resident audio helpers first so
        // Qwen4's ~21 GB language weights never double-load Unified Memory.
        self.coresident_audio_helpers.clear();
        self.loaded_runtime = None;
        self.engine_placement = None;
        self.parallel_slots_status = None;

        let started_at = Instant::now();
        let cancellation_flag = Arc::new(AtomicBool::new(false));
        let worker_cancel_flag = Arc::clone(&cancellation_flag);
        let (progress_sender, mut progress_receiver) =
            mpsc::unbounded_channel::<NgramProgressSample>();
        let worker_task = tokio::task::spawn_blocking(move || {
            run_blocking_ngram_job(job, worker_cancel_flag, progress_sender)
        });

        pump_ngram_progress_and_cancel(
            request_id,
            &cancellation_flag,
            &mut progress_receiver,
            command_inbox,
            event_writer,
        )
        .await?;

        emit_ngram_terminal_event(request_id, worker_task.await, started_at, event_writer).await
    }
}

async fn pump_ngram_progress_and_cancel<WriteTransport: AsyncWrite + Unpin>(
    request_id: RequestId,
    cancellation_flag: &AtomicBool,
    progress_receiver: &mut mpsc::UnboundedReceiver<NgramProgressSample>,
    command_inbox: &mut WorkerCommandInbox,
    event_writer: &mut ProtocolWriter<WriteTransport>,
) -> Result<(), WorkerRuntimeError> {
    let mut inbox_closed = false;
    loop {
        tokio::select! {
            maybe_progress = progress_receiver.recv() => {
                let Some(progress_sample) = maybe_progress else {
                    return Ok(());
                };
                event_writer
                    .send_event(&WorkerEvent::NgramDatabaseProgress {
                        request_id,
                        message: progress_sample.message,
                        mlx_memory_snapshot: progress_sample.mlx_memory_snapshot,
                    })
                    .await?;
            }
            command_result = command_inbox.next_command(), if !inbox_closed => {
                match command_result {
                    Ok(Some(WorkerCommand::Cancel { request_id: cancel_id }))
                        if cancel_id == request_id =>
                    {
                        cancellation_flag.store(true, Ordering::SeqCst);
                    }
                    Ok(Some(_other_command)) => {}
                    Ok(None) | Err(_) => {
                        // Daemon disconnected — cancel immediately so the blocking thread
                        // cannot survive as an orphaned GPU job.
                        cancellation_flag.store(true, Ordering::SeqCst);
                        inbox_closed = true;
                    }
                }
            }
        }
    }
}

async fn emit_ngram_terminal_event<WriteTransport: AsyncWrite + Unpin>(
    request_id: RequestId,
    task_result: Result<
        Result<ngram_database_contract::NgramWorkerOutcome, String>,
        tokio::task::JoinError,
    >,
    started_at: Instant,
    event_writer: &mut ProtocolWriter<WriteTransport>,
) -> Result<(), WorkerRuntimeError> {
    let elapsed_millis = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
    match task_result {
        Ok(Ok(outcome)) => {
            event_writer
                .send_event(&WorkerEvent::NgramDatabaseCompleted {
                    request_id,
                    outcome: Box::new(outcome),
                    elapsed_millis,
                })
                .await?;
        }
        Ok(Err(failure_reason)) => {
            event_writer
                .send_event(&WorkerEvent::NgramDatabaseFailed {
                    request_id,
                    reason: failure_reason,
                })
                .await?;
        }
        Err(join_error) => {
            event_writer
                .send_event(&WorkerEvent::NgramDatabaseFailed {
                    request_id,
                    reason: format!("N-gram worker task failed: {join_error}"),
                })
                .await?;
        }
    }
    Ok(())
}

#[cfg(feature = "family-qwen4-ngram")]
fn run_blocking_ngram_job(
    job: NgramWorkerJob,
    cancellation_flag: Arc<AtomicBool>,
    progress_sender: mpsc::UnboundedSender<NgramProgressSample>,
) -> Result<ngram_database_contract::NgramWorkerOutcome, String> {
    qwen4_ngram_compiler::worker_entry::execute_ngram_worker_job_with_cancel(
        job,
        cancellation_flag,
        |message| {
            let _ = progress_sender.send(NgramProgressSample {
                message: message.to_owned(),
                mlx_memory_snapshot: sample_ngram_mlx_memory_snapshot(),
            });
        },
    )
    .map_err(|error| error.to_string())
}

#[cfg(all(feature = "family-qwen4-ngram", feature = "direct-mlx"))]
fn sample_ngram_mlx_memory_snapshot() -> Option<WorkerMlxMemorySnapshot> {
    let snapshot = runtime_integration::sample_process_mlx_memory_snapshot().ok()?;
    let active_memory_bytes = u64::try_from(snapshot.active_memory_bytes()).unwrap_or(u64::MAX);
    let mlx_buffer_cache_bytes =
        u64::try_from(snapshot.mlx_buffer_cache_bytes()).unwrap_or(u64::MAX);
    let peak_memory_bytes = u64::try_from(snapshot.peak_memory_bytes())
        .unwrap_or(u64::MAX)
        .max(active_memory_bytes);
    Some(WorkerMlxMemorySnapshot {
        source: ipc_protocol::MlxMemorySnapshotSource::NgramDatabase,
        active_memory_bytes,
        mlx_buffer_cache_bytes,
        peak_memory_bytes,
        expert_payload_bytes: 0,
        model_core_payload_bytes: active_memory_bytes,
        context_state_payload_bytes: 0,
        memory_ceiling_utilization: None,
        memory_ledger: None,
    })
}

#[cfg(all(feature = "family-qwen4-ngram", not(feature = "direct-mlx")))]
fn sample_ngram_mlx_memory_snapshot() -> Option<WorkerMlxMemorySnapshot> {
    None
}

#[cfg(not(feature = "family-qwen4-ngram"))]
fn run_blocking_ngram_job(
    _job: NgramWorkerJob,
    _cancellation_flag: Arc<AtomicBool>,
    _progress_sender: mpsc::UnboundedSender<NgramProgressSample>,
) -> Result<ngram_database_contract::NgramWorkerOutcome, String> {
    Err("family-qwen4-ngram feature is disabled in this worker build".to_owned())
}
