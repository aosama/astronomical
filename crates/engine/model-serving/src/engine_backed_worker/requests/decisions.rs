//! Serializes one synchronous decisions request and publishes its cleanup event.

use crate::DecisionEngine as _;
use crate::engine_backed_worker::support::elapsed_millis_since;
use crate::engine_backed_worker::worker_engines::WorkerEngines;
use decision_contract::{DecisionFailure, HeadInputRequest};
use ipc_protocol::{DecisionsCommand, ProtocolWriter, WorkerEvent};
use tokio::io::AsyncWrite;

use crate::engine_backed_worker::WorkerRuntimeError;
use crate::engine_backed_worker::{EngineBackedWorker, LoadedRuntime};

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
}
