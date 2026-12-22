//! Steps one transcription request chunk-by-chunk across worker loop turns and
//! loads swapped speech-recognition runtimes.

use std::time::Instant;

use ipc_protocol::{
    ProtocolWriter, RequestId, TranscriptionCommand, WorkerEvent, WorkerModelCapabilities,
    WorkerModelConfiguration, WorkerTranscriptionCapabilities,
};
use tokio::io::AsyncWrite;
use transcription_contract::TranscriptionFailure;

use crate::engine_backed_worker::speech_model_swap::{
    map_helper_swap_load_failure, verified_helper_replacement,
};
use crate::engine_backed_worker::support::{
    ActiveTimedRequest, ModelFactoryRuntime, WorkerRuntimeError, elapsed_millis_since,
};
use crate::engine_backed_worker::worker_engines::{
    LoadedReplacementOf, ModelFactoryRuntimeOf, WorkerEngines,
};
use crate::engine_backed_worker::{EngineBackedWorker, LoadedRuntime};
use crate::{
    SpeechMemoryEngine as _, TranscriptionEngine as _, TranscriptionEngineLoadResult,
    TranscriptionEngineStep,
};

/// Active transcription request tracked across worker loop turns, noting
/// whether it runs on the co-resident helper beside a chat model or on the
/// primary transcription runtime.
pub(crate) struct ActiveTranscriptionRequest {
    timed: ActiveTimedRequest,
    uses_coresident_helper: bool,
}

impl ActiveTranscriptionRequest {
    pub(crate) fn request_id(&self) -> RequestId {
        self.timed.request_id
    }

    pub(crate) fn uses_coresident_helper(&self) -> bool {
        self.uses_coresident_helper
    }

    fn elapsed_millis(&self) -> u64 {
        self.timed.elapsed_millis()
    }
}

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    /// Loads a transcription engine at startup and announces readiness.
    pub(crate) async fn announce_transcription_readiness<WriteTransport>(
        &mut self,
        loaded_runtime: &mut crate::engine_backed_worker::worker_engines::LoadedRuntimeOf<Engines>,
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
    pub(in crate::engine_backed_worker) fn load_transcription_replacement(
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
        mut transcription_command: TranscriptionCommand,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ActiveTranscriptionRequest>, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let request_id = transcription_command.request_id;
        let requested_model_id = transcription_command.model.clone();
        let coresident_model = transcription_command.coresident_model.take();
        let uses_coresident_helper = coresident_model.is_some();
        // Start timing before `start_transcription` so `TranscriptionFinalized`
        // includes WAV decode/resampling and stays >= `TranscriptionCompleted`.
        let started_at = Instant::now();
        if uses_coresident_helper && !self.has_autoregressive_primary_runtime() {
            self.emit_transcription_failure_and_finalization(
                request_id,
                TranscriptionFailure::invalid_request(
                    "co-resident transcription requires an active autoregressive primary model",
                ),
                elapsed_millis_since(started_at),
                true,
                event_writer,
            )
            .await?;
            return Ok(None);
        }
        let start_outcome = self
            .begin_transcription_request(
                transcription_command,
                &requested_model_id,
                coresident_model.as_ref(),
            )
            .await;
        match start_outcome {
            Ok(()) => Ok(Some(ActiveTranscriptionRequest {
                timed: ActiveTimedRequest::starting_at(request_id, started_at),
                uses_coresident_helper,
            })),
            Err(failure_reason) => {
                self.emit_transcription_failure_and_finalization(
                    request_id,
                    failure_reason,
                    elapsed_millis_since(started_at),
                    uses_coresident_helper,
                    event_writer,
                )
                .await?;
                Ok(None)
            }
        }
    }

    async fn begin_transcription_request(
        &mut self,
        transcription_command: TranscriptionCommand,
        requested_model_id: &str,
        coresident_model: Option<&ipc_protocol::WorkerCoresidentModel>,
    ) -> Result<(), TranscriptionFailure> {
        let transcription_request = transcription_command.into_validated_request()?;
        if let Some(coresident_model) = coresident_model {
            let transcription_engine = self
                .ensure_coresident_transcription_engine(requested_model_id, coresident_model)
                .await?;
            return transcription_engine.start_transcription(&transcription_request);
        }
        match self.primary_transcription_engine() {
            Some(transcription_engine) => {
                transcription_engine.start_transcription(&transcription_request)
            }
            None => Err(TranscriptionFailure::fatal_execution(
                "the loaded model does not transcribe speech",
            )),
        }
    }

    /// Advances the active transcription by one audio chunk, completing when
    /// all chunks are decoded.
    pub(crate) async fn advance_transcription<WriteTransport>(
        &mut self,
        active_transcription: ActiveTranscriptionRequest,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ActiveTranscriptionRequest>, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let uses_coresident_helper = active_transcription.uses_coresident_helper;
        let step_outcome = match self.transcription_engine_for_slot(uses_coresident_helper) {
            Some(transcription_engine) => transcription_engine.advance_transcription(),
            None => Err(TranscriptionFailure::fatal_execution(
                "the loaded transcription engine was removed while transcribing",
            )),
        };
        match step_outcome {
            Ok(TranscriptionEngineStep::InProgress) => Ok(Some(active_transcription)),
            Ok(TranscriptionEngineStep::Completed(engine_output)) => {
                let request_id = active_transcription.request_id();
                let elapsed_millis = active_transcription
                    .elapsed_millis()
                    .max(engine_output.elapsed_millis);
                self.finish_transcription_request(
                    WorkerEvent::TranscriptionCompleted {
                        request_id,
                        text: engine_output.text,
                        detected_language: engine_output.detected_language,
                        duration_seconds: engine_output.duration_seconds,
                        elapsed_millis: engine_output.elapsed_millis,
                    },
                    request_id,
                    elapsed_millis,
                    uses_coresident_helper,
                    event_writer,
                )
                .await?;
                Ok(None)
            }
            Err(failure_reason) => {
                self.emit_transcription_failure_and_finalization(
                    active_transcription.request_id(),
                    failure_reason,
                    active_transcription.elapsed_millis(),
                    uses_coresident_helper,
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
        active_transcription: ActiveTranscriptionRequest,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let uses_coresident_helper = active_transcription.uses_coresident_helper;
        if let Some(transcription_engine) =
            self.transcription_engine_for_slot(uses_coresident_helper)
        {
            transcription_engine.cancel_transcription();
        }
        self.emit_transcription_failure_and_finalization(
            active_transcription.request_id(),
            TranscriptionFailure::Cancelled,
            active_transcription.elapsed_millis(),
            uses_coresident_helper,
            event_writer,
        )
        .await
    }

    async fn emit_transcription_failure_and_finalization<WriteTransport>(
        &mut self,
        request_id: RequestId,
        failure_reason: TranscriptionFailure,
        elapsed_millis: u64,
        uses_coresident_helper: bool,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        self.finish_transcription_request(
            WorkerEvent::TranscriptionFailed {
                request_id,
                reason: failure_reason,
            },
            request_id,
            elapsed_millis,
            uses_coresident_helper,
            event_writer,
        )
        .await
    }

    async fn finish_transcription_request<WriteTransport>(
        &mut self,
        terminal_event: WorkerEvent,
        request_id: RequestId,
        elapsed_millis: u64,
        uses_coresident_helper: bool,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        if uses_coresident_helper {
            // Drain the helper's post-cleanup sample without publishing it so
            // Observatory retains the resident chat model's memory ledger.
            if let Some(transcription_engine) =
                self.coresident_audio_helpers.transcription_engine_mut()
            {
                let _discarded_helper_telemetry =
                    transcription_engine.take_post_cleanup_memory_telemetry();
            }
            return Self::send_worker_event_pair(
                terminal_event,
                WorkerEvent::TranscriptionFinalized {
                    request_id,
                    elapsed_millis,
                    mlx_memory_snapshot: None,
                },
                event_writer,
            )
            .await;
        }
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

    fn transcription_engine_for_slot(
        &mut self,
        uses_coresident_helper: bool,
    ) -> Option<&mut Engines::SpeechToTextEngine> {
        if uses_coresident_helper {
            self.coresident_audio_helpers.transcription_engine_mut()
        } else {
            self.primary_transcription_engine()
        }
    }

    fn primary_transcription_engine(&mut self) -> Option<&mut Engines::SpeechToTextEngine> {
        match self.loaded_runtime.as_mut() {
            Some(LoadedRuntime::Transcription(transcription_engine)) => Some(transcription_engine),
            Some(LoadedRuntime::Autoregressive(_))
            | Some(LoadedRuntime::Image(_))
            | Some(LoadedRuntime::Embeddings(_))
            | Some(LoadedRuntime::Decisions(_))
            | Some(LoadedRuntime::Speech(_))
            | None => None,
        }
    }
}

pub(crate) fn transcription_model_capabilities(
    load_result: &TranscriptionEngineLoadResult,
) -> WorkerModelCapabilities {
    WorkerModelCapabilities::transcription(WorkerTranscriptionCapabilities {
        is_multilingual: load_result.is_multilingual,
    })
}
