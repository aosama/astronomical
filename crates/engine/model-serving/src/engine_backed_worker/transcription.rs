//! Serializes one synchronous transcription request and loads swapped
//! speech-recognition runtimes.

use ipc_protocol::{
    ProtocolWriter, RequestId, TranscriptionCommand, WorkerEvent, WorkerModelCapabilities,
    WorkerModelConfiguration, WorkerTranscriptionCapabilities,
};
use tokio::io::AsyncWrite;
use transcription_contract::TranscriptionFailure;

use super::speech_model_swap::verified_helper_replacement;
use super::support::{ModelFactoryRuntime, WorkerRuntimeError, elapsed_millis_since};
use super::worker_engines::{LoadedReplacementOf, ModelFactoryRuntimeOf, WorkerEngines};
use super::{EngineBackedWorker, LoadedRuntime};
use crate::{SpeechMemoryEngine as _, TranscriptionEngine as _, TranscriptionEngineLoadResult};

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
        let load_result = transcription_engine.load().map_err(|load_failure| {
            WorkerRuntimeError::InferenceEngineInitializationFailed {
                reason: format!("transcription engine initialization failed: {load_failure}"),
            }
        })?;
        let minimum = transcription_engine.minimum_mlx_memory_ceiling_bytes();
        self.announce_ready_with_memory_sample(
            load_result.model_id.clone(),
            transcription_model_capabilities(&load_result),
            minimum,
            event_writer,
        )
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
            tracing::error!(
                model_id = ?model_configuration.model_id(),
                reason = ?load_failure,
                "transcription engine load failed after swap creation"
            );
            WorkerRuntimeError::ModelSwapFailed {
                model_load_failure_reason: load_failure.to_string(),
            }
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

    /// Transcribes one audio command, or reports why it could not be transcribed.
    pub(crate) async fn start_transcription<WriteTransport>(
        &mut self,
        transcription_command: TranscriptionCommand,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let request_id = transcription_command.request_id;
        let started_at = std::time::Instant::now();
        let transcribe_outcome = match transcription_command.validated_request() {
            Err(validation_failure) => Err(validation_failure),
            Ok(transcription_request) => match self.loaded_runtime.as_mut() {
                Some(LoadedRuntime::Transcription(transcription_engine)) => {
                    transcription_engine.transcribe(&transcription_request)
                }
                Some(_) | None => Err(TranscriptionFailure::fatal_execution(
                    "the loaded model does not transcribe speech",
                )),
            },
        };
        let terminal_event = match transcribe_outcome {
            Ok(engine_output) => WorkerEvent::TranscriptionCompleted {
                request_id,
                text: engine_output.text,
                detected_language: engine_output.detected_language,
                duration_seconds: engine_output.duration_seconds,
                elapsed_millis: engine_output.elapsed_millis,
            },
            Err(failure_reason) => WorkerEvent::TranscriptionFailed {
                request_id,
                reason: failure_reason,
            },
        };
        let elapsed_millis = elapsed_millis_since(started_at);
        self.finish_helper_request(
            terminal_event,
            |mlx_memory_snapshot| WorkerEvent::TranscriptionFinalized {
                request_id,
                elapsed_millis,
                mlx_memory_snapshot,
            },
            event_writer,
        )
        .await
    }

    /// Refuses a transcription command that arrived while another request runs.
    pub(crate) async fn refuse_transcription_while_busy<WriteTransport>(
        &mut self,
        request_id: RequestId,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        self.finish_helper_request(
            WorkerEvent::TranscriptionFailed {
                request_id,
                reason: TranscriptionFailure::EngineBusy,
            },
            |mlx_memory_snapshot| WorkerEvent::TranscriptionFinalized {
                request_id,
                elapsed_millis: 0,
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
