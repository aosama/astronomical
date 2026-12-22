//! The requests a worker serves across many loop turns, one step per turn:
//! chat generation, image generation, speech, transcription, and decision
//! training. Helper modalities share how a command that arrives mid-request is
//! answered, so that lives here once.

use ipc_protocol::{
    ChatGenerationFailureReason, EmbeddingsFailureReason, ImageGenerationFailureReason,
    ProtocolReader, ProtocolWriter, RequestId, WorkerCommand, WorkerEvent,
};
use tokio::io::{AsyncRead, AsyncWrite};

use crate::engine_backed_worker::EngineBackedWorker;
use crate::engine_backed_worker::speech::ActiveSpeechGeneration;
use crate::engine_backed_worker::support::{
    ActiveImageGeneration, ActiveTimedRequest, ActiveWorkerRequest, WorkerRuntimeError,
};
use crate::engine_backed_worker::transcription::ActiveTranscriptionRequest;
use crate::engine_backed_worker::worker_engines::WorkerEngines;
use crate::model_generation_processor::ModelGenerationProcessor;

/// What a command that arrived during a stepped helper request asks of it.
pub(crate) enum CommandDuringRequest {
    /// The command was answered; the request goes on.
    Continue,
    /// The caller cancelled this request.
    Cancel,
}

enum SteppedTurnOutcome {
    Continue,
    Cancel,
    Advance,
}

type ProcessorActiveRequest<Processor> =
    ActiveWorkerRequest<<Processor as ModelGenerationProcessor>::RequestOutput>;

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    /// Runs the active request to its next yield.
    pub(crate) async fn serve_active_request<ReadTransport, WriteTransport>(
        &mut self,
        active_request: ProcessorActiveRequest<Engines::Processor>,
        command_reader: &mut ProtocolReader<ReadTransport>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ProcessorActiveRequest<Engines::Processor>>, WorkerRuntimeError>
    where
        ReadTransport: AsyncRead + Unpin,
        WriteTransport: AsyncWrite + Unpin,
    {
        match active_request {
            ActiveWorkerRequest::Autoregressive(current_generation) => {
                self.serve_active_autoregressive_request(
                    current_generation,
                    command_reader,
                    event_writer,
                )
                .await
            }
            ActiveWorkerRequest::Image(current_generation) => {
                self.serve_active_image_request(current_generation, command_reader, event_writer)
                    .await
            }
            ActiveWorkerRequest::Speech(active_speech) => {
                self.serve_active_speech_request(active_speech, command_reader, event_writer)
                    .await
            }
            ActiveWorkerRequest::Transcription(active_transcription) => {
                self.serve_active_transcription_request(
                    active_transcription,
                    command_reader,
                    event_writer,
                )
                .await
            }
            ActiveWorkerRequest::DecisionTraining(active_training) => {
                self.serve_active_decision_training(active_training, command_reader, event_writer)
                    .await
            }
        }
    }

    /// Starts an image, speech, transcription, or decision-training request from an idle worker.
    pub(crate) async fn start_stepped_request<WriteTransport>(
        &mut self,
        stepped_command: WorkerCommand,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ProcessorActiveRequest<Engines::Processor>>, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        match stepped_command {
            WorkerCommand::GenerateImage(generation_command) => Ok(self
                .start_image_generation(generation_command, event_writer)
                .await?
                .map(ActiveWorkerRequest::Image)),
            audio_command @ (WorkerCommand::GenerateSpeech(_)
            | WorkerCommand::TranscribeAudio(_)) => {
                self.start_audio_stepped_request(audio_command, event_writer)
                    .await
            }
            WorkerCommand::TrainDecisionModel(training_command) => Ok(self
                .start_decision_training(training_command, event_writer)
                .await?
                .map(ActiveWorkerRequest::DecisionTraining)),
            // The idle dispatch routes only stepped commands here; anything
            // else would vanish without an answer, so it stops the worker.
            _ => Err(WorkerRuntimeError::InferenceEngineGenerationFailed {
                reason: "a non-stepped command was routed to the stepped request handler"
                    .to_owned(),
            }),
        }
    }

    async fn start_audio_stepped_request<WriteTransport>(
        &mut self,
        audio_command: WorkerCommand,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ProcessorActiveRequest<Engines::Processor>>, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        match audio_command {
            WorkerCommand::GenerateSpeech(speech_command) => Ok(self
                .start_speech(speech_command, event_writer)
                .await?
                .map(ActiveWorkerRequest::Speech)),
            WorkerCommand::TranscribeAudio(transcription_command) => Ok(self
                .start_transcription(transcription_command, event_writer)
                .await?
                .map(ActiveWorkerRequest::Transcription)),
            _ => Ok(None),
        }
    }

    /// Runs one image generation to its next yield: a worker command either
    /// keeps the generation active or cancels it, and every otherwise-idle
    /// loop tick advances the generation.
    async fn serve_active_image_request<ReadTransport, WriteTransport>(
        &mut self,
        current_generation: ActiveImageGeneration,
        command_reader: &mut ProtocolReader<ReadTransport>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ProcessorActiveRequest<Engines::Processor>>, WorkerRuntimeError>
    where
        ReadTransport: AsyncRead + Unpin,
        WriteTransport: AsyncWrite + Unpin,
    {
        match self
            .poll_stepped_turn(
                current_generation.request_id,
                false,
                command_reader,
                event_writer,
            )
            .await?
        {
            SteppedTurnOutcome::Continue => {
                Ok(Some(ActiveWorkerRequest::Image(current_generation)))
            }
            SteppedTurnOutcome::Cancel => {
                self.cancel_image_generation(current_generation, event_writer)
                    .await?;
                Ok(None)
            }
            SteppedTurnOutcome::Advance => Ok(self
                .advance_image_generation(current_generation, event_writer)
                .await?
                .map(ActiveWorkerRequest::Image)),
        }
    }

    /// Speaks one segment per otherwise idle loop turn; a command that
    /// arrives first is answered without disturbing the request, unless it
    /// cancels it.
    async fn serve_active_speech_request<ReadTransport, WriteTransport>(
        &mut self,
        active_speech: ActiveSpeechGeneration,
        command_reader: &mut ProtocolReader<ReadTransport>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ProcessorActiveRequest<Engines::Processor>>, WorkerRuntimeError>
    where
        ReadTransport: AsyncRead + Unpin,
        WriteTransport: AsyncWrite + Unpin,
    {
        match self
            .poll_stepped_turn(
                active_speech.request_id,
                active_speech.uses_coresident_helper(),
                command_reader,
                event_writer,
            )
            .await?
        {
            SteppedTurnOutcome::Continue => Ok(Some(ActiveWorkerRequest::Speech(active_speech))),
            SteppedTurnOutcome::Cancel => {
                self.cancel_speech(active_speech, event_writer).await?;
                Ok(None)
            }
            SteppedTurnOutcome::Advance => Ok(self
                .advance_speech(active_speech, event_writer)
                .await?
                .map(ActiveWorkerRequest::Speech)),
        }
    }

    /// Transcribes one 30-second audio window per otherwise idle loop turn so
    /// cancellation, memory-limit updates, and busy refusals are answered
    /// between chunks instead of blocking on long multi-minute recordings.
    async fn serve_active_transcription_request<ReadTransport, WriteTransport>(
        &mut self,
        active_transcription: ActiveTranscriptionRequest,
        command_reader: &mut ProtocolReader<ReadTransport>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ProcessorActiveRequest<Engines::Processor>>, WorkerRuntimeError>
    where
        ReadTransport: AsyncRead + Unpin,
        WriteTransport: AsyncWrite + Unpin,
    {
        match self
            .poll_stepped_turn(
                active_transcription.request_id(),
                active_transcription.uses_coresident_helper(),
                command_reader,
                event_writer,
            )
            .await?
        {
            SteppedTurnOutcome::Continue => Ok(Some(ActiveWorkerRequest::Transcription(
                active_transcription,
            ))),
            SteppedTurnOutcome::Cancel => {
                self.cancel_transcription(active_transcription, event_writer)
                    .await?;
                Ok(None)
            }
            SteppedTurnOutcome::Advance => Ok(self
                .advance_transcription(active_transcription, event_writer)
                .await?
                .map(ActiveWorkerRequest::Transcription)),
        }
    }

    /// Trains one step per otherwise idle loop turn; a command that arrives
    /// first is answered without disturbing the training, unless it cancels it.
    async fn serve_active_decision_training<ReadTransport, WriteTransport>(
        &mut self,
        active_training: ActiveTimedRequest,
        command_reader: &mut ProtocolReader<ReadTransport>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ProcessorActiveRequest<Engines::Processor>>, WorkerRuntimeError>
    where
        ReadTransport: AsyncRead + Unpin,
        WriteTransport: AsyncWrite + Unpin,
    {
        match self
            .poll_stepped_turn(
                active_training.request_id,
                false,
                command_reader,
                event_writer,
            )
            .await?
        {
            SteppedTurnOutcome::Continue => {
                Ok(Some(ActiveWorkerRequest::DecisionTraining(active_training)))
            }
            SteppedTurnOutcome::Cancel => {
                self.cancel_decision_training(active_training, event_writer)
                    .await?;
                Ok(None)
            }
            SteppedTurnOutcome::Advance => Ok(self
                .advance_decision_training(active_training, event_writer)
                .await?
                .map(ActiveWorkerRequest::DecisionTraining)),
        }
    }

    async fn poll_stepped_turn<ReadTransport, WriteTransport>(
        &mut self,
        active_request_id: RequestId,
        is_coresident_helper: bool,
        command_reader: &mut ProtocolReader<ReadTransport>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<SteppedTurnOutcome, WorkerRuntimeError>
    where
        ReadTransport: AsyncRead + Unpin,
        WriteTransport: AsyncWrite + Unpin,
    {
        tokio::select! {
            biased;
            next_command = command_reader.next_command() => {
                let command_during_request = match next_command? {
                    Some(worker_command) => {
                        self.answer_command_during_request(
                            worker_command,
                            active_request_id,
                            is_coresident_helper,
                            event_writer,
                        )
                        .await?
                    }
                    // The daemon closed the channel; nobody is left to receive the result.
                    None => CommandDuringRequest::Cancel,
                };
                Ok(match command_during_request {
                    CommandDuringRequest::Continue => SteppedTurnOutcome::Continue,
                    CommandDuringRequest::Cancel => SteppedTurnOutcome::Cancel,
                })
            }
            () = tokio::task::yield_now() => Ok(SteppedTurnOutcome::Advance),
        }
    }

    /// Answers a command that arrived while an image, speech, transcription, or
    /// training request runs: another request is refused as busy, a memory
    /// limit is taken at once by the loaded engine (unless a co-resident helper
    /// is actively stepping), and a cancel for this request is handed back.
    pub(crate) async fn answer_command_during_request<WriteTransport>(
        &mut self,
        worker_command: WorkerCommand,
        active_request_id: RequestId,
        is_coresident_helper: bool,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<CommandDuringRequest, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        match worker_command {
            WorkerCommand::Cancel { request_id } if request_id == active_request_id => {
                return Ok(CommandDuringRequest::Cancel);
            }
            WorkerCommand::Generate(generation_command)
            | WorkerCommand::CountChatTokens(generation_command) => {
                event_writer
                    .send_event(&WorkerEvent::Failed {
                        request_id: generation_command.request_id,
                        reason: ChatGenerationFailureReason::EngineBusy,
                    })
                    .await?;
            }
            // Taken between two steps of the request (issue #2681); the
            // engine refuses a ceiling below what the request holds.
            // While a co-resident audio helper is actively stepping beside an
            // autoregressive chat model, refuse live ceiling moves so the
            // active helper is never dropped mid-request.
            WorkerCommand::UpdateMlxMemoryLimit {
                effective_mlx_memory_ceiling_bytes,
                configuration_generation,
            } => {
                self.answer_memory_limit_during_request(
                    effective_mlx_memory_ceiling_bytes,
                    configuration_generation,
                    is_coresident_helper,
                    event_writer,
                )
                .await?;
            }
            other_command => {
                self.refuse_request_while_busy(other_command, event_writer)
                    .await?
            }
        }
        Ok(CommandDuringRequest::Continue)
    }

    async fn answer_memory_limit_during_request<WriteTransport>(
        &mut self,
        effective_mlx_memory_ceiling_bytes: u64,
        configuration_generation: String,
        is_coresident_helper: bool,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        if is_coresident_helper {
            return self
                .emit_mlx_memory_limit_rejection(
                    effective_mlx_memory_ceiling_bytes,
                    "the limit can't change while a co-resident audio request is running; try again when it ends",
                    event_writer,
                )
                .await;
        }
        self.update_mlx_memory_limit(
            effective_mlx_memory_ceiling_bytes,
            configuration_generation,
            event_writer,
        )
        .await
    }

    /// Refuses an image, embeddings, decisions, speech, or transcription
    /// request because another request is running. Any other command needs no answer.
    pub(crate) async fn refuse_request_while_busy<WriteTransport>(
        &mut self,
        busy_command: WorkerCommand,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        match busy_command {
            WorkerCommand::GenerateImage(generation_command) => {
                self.emit_image_failure_and_finalization(
                    generation_command.request_id,
                    ImageGenerationFailureReason::EngineBusy,
                    0,
                    event_writer,
                )
                .await
            }
            WorkerCommand::GenerateEmbeddings(embeddings_command) => {
                send_busy_refusal_events(
                    WorkerEvent::EmbeddingsFailed {
                        request_id: embeddings_command.request_id,
                        reason: EmbeddingsFailureReason::EngineBusy,
                    },
                    WorkerEvent::EmbeddingsFinalized {
                        request_id: embeddings_command.request_id,
                        elapsed_millis: 0,
                        mlx_memory_snapshot: None,
                    },
                    event_writer,
                )
                .await
            }
            WorkerCommand::GenerateDecisions(decisions_command) => {
                refuse_decisions_command_while_busy(decisions_command.request_id, event_writer)
                    .await
            }
            WorkerCommand::TrainDecisionModel(training_command) => {
                refuse_decisions_command_while_busy(training_command.request_id, event_writer).await
            }
            WorkerCommand::GenerateSpeech(speech_command) => {
                send_busy_refusal_events(
                    WorkerEvent::SpeechFailed {
                        request_id: speech_command.request_id,
                        reason: speech_contract::SpeechFailure::EngineBusy,
                    },
                    WorkerEvent::SpeechFinalized {
                        request_id: speech_command.request_id,
                        elapsed_millis: 0,
                        mlx_memory_snapshot: None,
                    },
                    event_writer,
                )
                .await
            }
            WorkerCommand::TranscribeAudio(transcription_command) => {
                send_busy_refusal_events(
                    WorkerEvent::TranscriptionFailed {
                        request_id: transcription_command.request_id,
                        reason: transcription_contract::TranscriptionFailure::EngineBusy,
                    },
                    WorkerEvent::TranscriptionFinalized {
                        request_id: transcription_command.request_id,
                        elapsed_millis: 0,
                        mlx_memory_snapshot: None,
                    },
                    event_writer,
                )
                .await
            }
            _ => Ok(()),
        }
    }
}

async fn refuse_decisions_command_while_busy<WriteTransport>(
    request_id: RequestId,
    event_writer: &mut ProtocolWriter<WriteTransport>,
) -> Result<(), WorkerRuntimeError>
where
    WriteTransport: AsyncWrite + Unpin,
{
    send_busy_refusal_events(
        WorkerEvent::DecisionsFailed {
            request_id,
            reason: decision_contract::DecisionFailure::EngineBusy,
        },
        WorkerEvent::DecisionsFinalized {
            request_id,
            elapsed_millis: 0,
            mlx_memory_snapshot: None,
        },
        event_writer,
    )
    .await
}

/// Sends a paired failure + finalization event for a busy helper refusal
/// without touching or stealing telemetry from the active request's engine.
async fn send_busy_refusal_events<WriteTransport>(
    failed_event: WorkerEvent,
    finalized_event: WorkerEvent,
    event_writer: &mut ProtocolWriter<WriteTransport>,
) -> Result<(), WorkerRuntimeError>
where
    WriteTransport: AsyncWrite + Unpin,
{
    event_writer.send_event(&failed_event).await?;
    event_writer.send_event(&finalized_event).await?;
    Ok(())
}
