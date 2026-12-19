//! Steps one transcription request chunk-by-chunk across worker loop turns and
//! loads swapped speech-recognition runtimes.

use std::time::Instant;

use ipc_protocol::{
    ProtocolWriter, RequestId, TranscriptionCommand, WorkerEvent, WorkerModelCapabilities,
    WorkerModelConfiguration, WorkerTranscriptionCapabilities,
};
use tokio::io::AsyncWrite;
use transcription_contract::TranscriptionFailure;

use super::speech_model_swap::{map_helper_swap_load_failure, verified_helper_replacement};
use super::support::{
    ActiveTimedRequest, ModelFactoryRuntime, WorkerRuntimeError, elapsed_millis_since,
};
use super::worker_engines::{LoadedReplacementOf, ModelFactoryRuntimeOf, WorkerEngines};
use super::{EngineBackedWorker, LoadedRuntime};
use crate::{
    SpeechMemoryEngine as _, TranscriptionEngine as _, TranscriptionEngineLoadResult,
    TranscriptionEngineStep,
};

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    /// Loads a transcription engine at startup and announces readiness.
    pub(crate) async fn announce_transcription_readiness<WriteTransport>(
        &mut self,
        loaded_runtime: &mut super::worker_engines::LoadedRuntimeOf<Engines>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let LoadedRuntime::Transcription(transcription_engine) = loaded_runtime else {
            return Ok(());
        };
        let load_outcome = transcription_engine.load().map(|load_result| {
            let minimum = transcription_engine.minimum_mlx_memory_ceiling_bytes();
            (
                load_result.model_id.clone(),
                transcription_model_capabilities(&load_result),
                minimum,
            )
        });
        self.announce_helper_readiness("transcription", load_outcome, event_writer)
            .await
    }

    /// Loads a transcription replacement during `SwapModel`.
    pub(super) fn load_transcription_replacement(
        &self,
        factory_runtime: ModelFactoryRuntimeOf<Engines>,
        model_configuration: &WorkerModelConfiguration,
    ) -> Result<LoadedReplacementOf<Engines>, WorkerRuntimeError> {
        let ModelFactoryRuntime::Transcription(mut transcription_engine) = factory_runtime else {
            return Err(WorkerRuntimeError::ModelSwapFailed {
                model_load_failure_reason: "the selected model is not a transcription model"
                    .to_owned(),
            });
        };
        let load_result = transcription_engine.load().map_err(|load_failure| {
            map_helper_swap_load_failure("transcription", model_configuration, load_failure)
        })?;
        let minimum = transcription_engine.minimum_mlx_memory_ceiling_bytes();
        verified_helper_replacement::<Engines>(
            LoadedRuntime::Transcription(transcription_engine),
            load_result.model_id.clone(),
            transcription_model_capabilities(&load_result),
            minimum,
            model_configuration,
            "loaded transcription model identity does not match the selected model",
        )
    }

    /// Validates and prepares one audio command for chunk-by-chunk decoding, or
    /// immediately reports why it could not start.
    pub(crate) async fn start_transcription<WriteTransport>(
        &mut self,
        transcription_command: TranscriptionCommand,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ActiveTimedRequest>, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let request_id = transcription_command.request_id;
        // Start timing before `start_transcription` so `TranscriptionFinalized`
        // includes WAV decode/resampling and stays >= `TranscriptionCompleted`.
        let started_at = Instant::now();
        let start_outcome = match transcription_command.into_validated_request() {
            Err(validation_failure) => Err(validation_failure),
            Ok(transcription_request) => match self.loaded_runtime.as_mut() {
                Some(LoadedRuntime::Transcription(transcription_engine)) => {
                    transcription_engine.start_transcription(&transcription_request)
                }
                Some(_) | None => Err(TranscriptionFailure::fatal_execution(
                    "the loaded model does not transcribe speech",
                )),
            },
        };
        match start_outcome {
            Ok(()) => Ok(Some(ActiveTimedRequest::starting_at(
                request_id,
                started_at,
            ))),
            Err(failure_reason) => {
                self.emit_transcription_failure_and_finalization(
                    request_id,
                    failure_reason,
                    elapsed_millis_since(started_at),
                    event_writer,
                )
                .await?;
                Ok(None)
            }
        }
    }

    /// Advances the active transcription by one audio chunk, completing when
    /// all chunks are decoded.
    pub(crate) async fn advance_transcription<WriteTransport>(
        &mut self,
        active_transcription: ActiveTimedRequest,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ActiveTimedRequest>, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let step_outcome = match self.loaded_runtime.as_mut() {
            Some(LoadedRuntime::Transcription(transcription_engine)) => {
                transcription_engine.advance_transcription()
            }
            Some(_) | None => Err(TranscriptionFailure::fatal_execution(
                "the loaded transcription engine was removed while transcribing",
            )),
        };
        match step_outcome {
            Ok(TranscriptionEngineStep::InProgress) => Ok(Some(active_transcription)),
            Ok(TranscriptionEngineStep::Completed(engine_output)) => {
                let request_id = active_transcription.request_id;
                let elapsed_millis = active_transcription
                    .elapsed_millis()
                    .max(engine_output.elapsed_millis);
                self.finish_helper_request(
                    WorkerEvent::TranscriptionCompleted {
                        request_id,
                        text: engine_output.text,
                        detected_language: engine_output.detected_language,
                        duration_seconds: engine_output.duration_seconds,
                        elapsed_millis: engine_output.elapsed_millis,
                    },
                    |mlx_memory_snapshot| WorkerEvent::TranscriptionFinalized {
                        request_id,
                        elapsed_millis,
                        mlx_memory_snapshot,
                    },
                    event_writer,
                )
                .await?;
                Ok(None)
            }
            Err(failure_reason) => {
                self.emit_transcription_failure_and_finalization(
                    active_transcription.request_id,
                    failure_reason,
                    active_transcription.elapsed_millis(),
                    event_writer,
                )
                .await?;
                Ok(None)
            }
        }
    }

    /// Stops an active transcription between chunks and publishes cleanup finalization.
    pub(crate) async fn cancel_transcription<WriteTransport>(
        &mut self,
        active_transcription: ActiveTimedRequest,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        if let Some(LoadedRuntime::Transcription(transcription_engine)) =
            self.loaded_runtime.as_mut()
        {
            transcription_engine.cancel_transcription();
        }
        self.emit_transcription_failure_and_finalization(
            active_transcription.request_id,
            TranscriptionFailure::Cancelled,
            active_transcription.elapsed_millis(),
            event_writer,
        )
        .await
    }

    async fn emit_transcription_failure_and_finalization<WriteTransport>(
        &mut self,
        request_id: RequestId,
        failure_reason: TranscriptionFailure,
        elapsed_millis: u64,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        self.finish_helper_request(
            WorkerEvent::TranscriptionFailed {
                request_id,
                reason: failure_reason,
            },
            |mlx_memory_snapshot| WorkerEvent::TranscriptionFinalized {
                request_id,
                elapsed_millis,
                mlx_memory_snapshot,
            },
            event_writer,
        )
        .await
    }
}

pub(crate) fn transcription_model_capabilities(
    load_result: &TranscriptionEngineLoadResult,
) -> WorkerModelCapabilities {
    WorkerModelCapabilities::transcription(WorkerTranscriptionCapabilities {
        is_multilingual: load_result.is_multilingual,
    })
}
