//! Serializes one synchronous decisions request and publishes its cleanup event.

use super::support::elapsed_millis_since;
use super::worker_engines::WorkerEngines;
use crate::DecisionEngine as _;
use decision_contract::{DecisionFailure, HeadInputRequest};
use ipc_protocol::{DecisionsCommand, ProtocolWriter, RequestId, WorkerEvent};
use tokio::io::AsyncWrite;

use super::WorkerRuntimeError;
use super::{EngineBackedWorker, LoadedRuntime};

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    /// Answers one decisions command, or reports why it could not be answered.
    ///
    /// The questions are parsed again here although the daemon already
    /// parsed them: the worker does not trust what crosses its boundary.
    pub(crate) async fn start_decisions<WriteTransport>(
        &mut self,
        decisions_command: DecisionsCommand,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let request_id = decisions_command.request_id;
        let started_at = std::time::Instant::now();
        let decide_outcome = match decisions_command.validated_questions() {
            Err(validation_error) => Err(DecisionFailure::invalid_request(
                &validation_error.to_string(),
            )),
            Ok(questions) => match self.loaded_runtime.as_mut() {
                Some(LoadedRuntime::Decisions(decision_engine)) => decision_engine.decide(
                    &decisions_command.state,
                    &questions,
                    HeadInputRequest::Omit,
                ),
                Some(_) | None => Err(DecisionFailure::fatal_execution(
                    "the loaded model does not answer decision requests",
                )),
            },
        };
        let terminal_event = match decide_outcome {
            Ok(engine_output) => WorkerEvent::DecisionsCompleted {
                request_id,
                question_outcomes: engine_output.question_outcomes,
                input_token_count: engine_output.input_token_count,
                elapsed_millis: engine_output.elapsed_millis,
            },
            Err(failure_reason) => WorkerEvent::DecisionsFailed {
                request_id,
                reason: failure_reason,
            },
        };
        let elapsed_millis = elapsed_millis_since(started_at);
        self.finish_helper_request(
            terminal_event,
            |mlx_memory_snapshot| WorkerEvent::DecisionsFinalized {
                request_id,
                elapsed_millis,
                mlx_memory_snapshot,
            },
            event_writer,
        )
        .await
    }

    /// Runs a request that answers in one forward pass and leaves nothing
    /// active behind it: a decisions command or an embeddings command.
    pub(crate) async fn start_single_shot_request<WriteTransport>(
        &mut self,
        single_shot_command: ipc_protocol::WorkerCommand,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        use ipc_protocol::WorkerCommand;
        match single_shot_command {
            WorkerCommand::GenerateDecisions(decisions_command) => {
                self.start_decisions(decisions_command, event_writer).await
            }
            WorkerCommand::GenerateEmbeddings(embeddings_command) => {
                self.start_embeddings(embeddings_command, event_writer)
                    .await
            }
            WorkerCommand::TranscribeAudio(transcription_command) => {
                self.start_transcription(transcription_command, event_writer)
                    .await
            }
            // The idle dispatch routes only single-shot commands here.
            _ => Ok(()),
        }
    }

    /// Refuses a decisions command that arrived while another request runs.
    pub(crate) async fn refuse_decisions_while_busy<WriteTransport>(
        &mut self,
        request_id: RequestId,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        self.finish_helper_request(
            WorkerEvent::DecisionsFailed {
                request_id,
                reason: DecisionFailure::EngineBusy,
            },
            |mlx_memory_snapshot| WorkerEvent::DecisionsFinalized {
                request_id,
                elapsed_millis: 0,
                mlx_memory_snapshot,
            },
            event_writer,
        )
        .await
    }
}
