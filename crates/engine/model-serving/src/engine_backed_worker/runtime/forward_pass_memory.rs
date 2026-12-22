//! Shared MLX memory observations and event emission helpers for non-autoregressive
//! helper engines (embeddings, decisions, speech, and transcription).

use ipc_protocol::{
    MlxMemorySnapshotSource, ProtocolWriter, WorkerEvent, WorkerMlxMemorySnapshot,
    WorkerModelCapabilities,
};
use tokio::io::AsyncWrite;

use crate::engine_backed_worker::output::finalized_memory_snapshot;
use crate::engine_backed_worker::worker_engines::{LoadedRuntimeOf, WorkerEngines};
use crate::engine_backed_worker::{EngineBackedWorker, LoadedRuntime, WorkerRuntimeError};
use crate::memory::telemetry::MlxMemoryTelemetry;
use crate::{DecisionEngine as _, EmbeddingEngine as _, SpeechMemoryEngine as _};

/// The idle memory observation of a non-autoregressive helper engine. Other
/// runtimes report through their own arms, so they yield nothing here.
pub(in crate::engine_backed_worker) fn forward_pass_engine_memory_telemetry<
    Engines: WorkerEngines,
>(
    loaded_runtime: &LoadedRuntimeOf<Engines>,
) -> Option<MlxMemoryTelemetry> {
    match loaded_runtime {
        LoadedRuntime::Embeddings(embedding_engine) => {
            embedding_engine.collect_mlx_memory_telemetry()
        }
        LoadedRuntime::Decisions(decision_engine) => decision_engine.collect_mlx_memory_telemetry(),
        LoadedRuntime::Speech(speech_engine) => speech_engine.collect_mlx_memory_telemetry(),
        LoadedRuntime::Transcription(transcription_engine) => {
            transcription_engine.collect_mlx_memory_telemetry()
        }
        LoadedRuntime::Autoregressive(_) | LoadedRuntime::Image(_) => None,
    }
}

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    /// Sends two consecutive worker events (such as a request failure followed
    /// immediately by its finalization event).
    pub(crate) async fn send_worker_event_pair<WriteTransport>(
        first_event: WorkerEvent,
        second_event: WorkerEvent,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        event_writer.send_event(&first_event).await?;
        event_writer.send_event(&second_event).await?;
        Ok(())
    }

    /// Takes the post-cleanup MLX memory observation from whichever helper
    /// engine (embeddings, decisions, speech, or transcription) is loaded.
    pub(crate) fn take_helper_post_cleanup_snapshot(&mut self) -> Option<WorkerMlxMemorySnapshot> {
        let post_cleanup_telemetry = match self.loaded_runtime.as_mut()? {
            LoadedRuntime::Embeddings(embedding_engine) => {
                embedding_engine.take_post_cleanup_memory_telemetry()
            }
            LoadedRuntime::Decisions(decision_engine) => {
                decision_engine.take_post_cleanup_memory_telemetry()
            }
            LoadedRuntime::Speech(speech_engine) => {
                speech_engine.take_post_cleanup_memory_telemetry()
            }
            LoadedRuntime::Transcription(transcription_engine) => {
                transcription_engine.take_post_cleanup_memory_telemetry()
            }
            LoadedRuntime::Autoregressive(_) | LoadedRuntime::Image(_) => None,
        };
        finalized_memory_snapshot(post_cleanup_telemetry)
    }

    /// Emits a helper request's terminal event (completed or failed) followed
    /// immediately by its finalized event carrying the post-cleanup MLX memory
    /// observation.
    pub(crate) async fn finish_helper_request<WriteTransport>(
        &mut self,
        terminal_event: WorkerEvent,
        build_finalized_event: impl FnOnce(Option<WorkerMlxMemorySnapshot>) -> WorkerEvent,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let mlx_memory_snapshot = self.take_helper_post_cleanup_snapshot();
        let finalized_event = build_finalized_event(mlx_memory_snapshot);
        Self::send_worker_event_pair(terminal_event, finalized_event, event_writer).await
    }

    /// Announces a non-autoregressive loaded model's readiness and initial
    /// MLX memory observation.
    pub(crate) async fn announce_ready_with_memory_sample<WriteTransport>(
        &mut self,
        model_id: String,
        capabilities: WorkerModelCapabilities,
        minimum_mlx_memory_ceiling_bytes: u64,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        self.minimum_mlx_memory_ceiling_bytes = minimum_mlx_memory_ceiling_bytes;
        event_writer
            .send_event(&WorkerEvent::Ready {
                capabilities,
                model_id,
            })
            .await?;
        self.emit_mlx_memory_sample(MlxMemorySnapshotSource::ModelLoaded, event_writer)
            .await
    }
}
