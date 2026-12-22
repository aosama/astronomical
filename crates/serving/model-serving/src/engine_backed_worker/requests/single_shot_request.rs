//! Dispatches idle single-shot helper commands (decisions and embeddings)
//! that complete in one forward pass and leave no active stepped state.

use ipc_protocol::{ProtocolWriter, WorkerCommand};
use tokio::io::AsyncWrite;

use crate::WorkerRuntimeError;
use crate::engine_backed_worker::EngineBackedWorker;
use crate::engine_backed_worker::worker_engines::WorkerEngines;

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    /// Runs a request that answers in one forward pass and leaves nothing
    /// active behind it: a decisions command or an embeddings command.
    pub(crate) async fn start_single_shot_request<WriteTransport>(
        &mut self,
        single_shot_command: WorkerCommand,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        match single_shot_command {
            WorkerCommand::GenerateDecisions(decisions_command) => {
                self.start_decisions(decisions_command, event_writer).await
            }
            WorkerCommand::GenerateEmbeddings(embeddings_command) => {
                self.start_embeddings(embeddings_command, event_writer)
                    .await
            }
            // The idle dispatch routes only single-shot commands here.
            _ => Ok(()),
        }
    }
}
