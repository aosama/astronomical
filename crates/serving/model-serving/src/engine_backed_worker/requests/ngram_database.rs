//! Executes Qwen4 Layer-1 PLE N-gram jobs on a dedicated blocking thread while
//! streaming live progress lines over the worker IPC event stream.

use std::time::Instant;

use ipc_protocol::{ProtocolWriter, RequestId, WorkerEvent};
use ngram_database_contract::NgramWorkerJob;
use tokio::io::AsyncWrite;
use tokio::sync::mpsc;

use crate::engine_backed_worker::EngineBackedWorker;
use crate::engine_backed_worker::support::WorkerRuntimeError;
use crate::engine_backed_worker::worker_engines::WorkerEngines;

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    pub(crate) async fn serve_ngram_database_command<WriteTransport>(
        &mut self,
        request_id: RequestId,
        job: NgramWorkerJob,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        // Release any resident MLX model and co-resident audio helpers first so
        // Qwen4's ~21 GB language weights never double-load Unified Memory.
        self.coresident_audio_helpers.clear();
        self.loaded_runtime = None;
        self.engine_placement = None;
        self.parallel_slots_status = None;

        let started_at = Instant::now();
        let (progress_sender, mut progress_receiver) = mpsc::unbounded_channel::<String>();
        let worker_task =
            tokio::task::spawn_blocking(move || run_blocking_ngram_job(job, progress_sender));

        while let Some(progress_line) = progress_receiver.recv().await {
            event_writer
                .send_event(&WorkerEvent::NgramDatabaseProgress {
                    request_id,
                    message: progress_line,
                })
                .await?;
        }

        let elapsed_millis = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        match worker_task.await {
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
}

#[cfg(feature = "family-qwen4-ngram")]
fn run_blocking_ngram_job(
    job: NgramWorkerJob,
    progress_sender: mpsc::UnboundedSender<String>,
) -> Result<ngram_database_contract::NgramWorkerOutcome, String> {
    qwen4_ngram_compiler::worker_entry::execute_ngram_worker_job(job, |message| {
        let _ = progress_sender.send(message.to_owned());
    })
    .map_err(|error| error.to_string())
}

#[cfg(not(feature = "family-qwen4-ngram"))]
fn run_blocking_ngram_job(
    _job: NgramWorkerJob,
    _progress_sender: mpsc::UnboundedSender<String>,
) -> Result<ngram_database_contract::NgramWorkerOutcome, String> {
    Err("family-qwen4-ngram feature is disabled in this worker build".to_owned())
}
