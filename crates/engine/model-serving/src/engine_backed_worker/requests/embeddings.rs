//! Serializes one synchronous embeddings request and publishes its cleanup event.

use crate::engine_backed_worker::support::elapsed_millis_since;
use crate::engine_backed_worker::worker_engines::WorkerEngines;
use ipc_protocol::{
    EmbeddingsCommand, EmbeddingsFailureReason, ProtocolWriter, RequestId, WorkerEvent,
};
use tokio::io::AsyncWrite;

use crate::EmbeddingEngine;
use crate::engine_backed_worker::WorkerRuntimeError;
use crate::engine_backed_worker::{EngineBackedWorker, LoadedRuntime};

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    pub(crate) async fn start_embeddings<WriteTransport>(
        &mut self,
        embeddings_command: EmbeddingsCommand,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let request_id = embeddings_command.request_id;
        if let Err(validation_error) = embeddings_command.validate() {
            return self
                .emit_embeddings_failure_and_finalization(
                    request_id,
                    EmbeddingsFailureReason::invalid_request(validation_error.to_string()),
                    0,
                    event_writer,
                )
                .await;
        }
        let started_at = std::time::Instant::now();
        let embed_outcome = match self.loaded_runtime.as_mut() {
            Some(LoadedRuntime::Embeddings(embedding_engine)) => {
                embedding_engine.embed(&embeddings_command)
            }
            Some(_) | None => Err(EmbeddingsFailureReason::FatalExecution {
                reason: "the loaded model does not support embeddings".to_owned(),
            }),
        };
        match embed_outcome {
            Ok(engine_output) => {
                let finalized_elapsed_millis = engine_output
                    .elapsed_millis
                    .max(elapsed_millis_since(started_at));
                self.finish_helper_request(
                    WorkerEvent::EmbeddingsCompleted {
                        request_id,
                        embeddings: engine_output.embeddings,
                        input_token_counts: engine_output.input_token_counts,
                        elapsed_millis: engine_output.elapsed_millis,
                    },
                    |mlx_memory_snapshot| WorkerEvent::EmbeddingsFinalized {
                        request_id,
                        elapsed_millis: finalized_elapsed_millis,
                        mlx_memory_snapshot,
                    },
                    event_writer,
                )
                .await
            }
            Err(failure_reason) => {
                self.emit_embeddings_failure_and_finalization(
                    request_id,
                    failure_reason,
                    elapsed_millis_since(started_at),
                    event_writer,
                )
                .await
            }
        }
    }

    async fn emit_embeddings_failure_and_finalization<WriteTransport>(
        &mut self,
        request_id: RequestId,
        failure_reason: EmbeddingsFailureReason,
        elapsed_millis: u64,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        self.finish_helper_request(
            WorkerEvent::EmbeddingsFailed {
                request_id,
                reason: bounded_embeddings_failure_reason(failure_reason),
            },
            |mlx_memory_snapshot| WorkerEvent::EmbeddingsFinalized {
                request_id,
                elapsed_millis,
                mlx_memory_snapshot,
            },
            event_writer,
        )
        .await
    }
}

fn bounded_embeddings_failure_reason(
    failure_reason: EmbeddingsFailureReason,
) -> EmbeddingsFailureReason {
    match failure_reason {
        EmbeddingsFailureReason::InvalidRequest { reason } => {
            EmbeddingsFailureReason::InvalidRequest {
                reason: reason.chars().take(256).collect(),
            }
        }
        EmbeddingsFailureReason::FatalExecution { reason } => {
            EmbeddingsFailureReason::FatalExecution {
                reason: reason.chars().take(256).collect(),
            }
        }
        other_failure_reason => other_failure_reason,
    }
}
