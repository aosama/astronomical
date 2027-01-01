//! Protocol startup and command-loop orchestration for the engine-backed worker.

use crate::DecisionEngine as _;
use crate::EmbeddingEngine as _;
use crate::engine_backed_worker::worker_engines::{
    LoadedRuntimeOf, RequestOutputOf, WorkerEngines,
};
use ipc_protocol::{
    MlxMemorySnapshotSource, ProtocolReader, ProtocolWriter, WorkerDecisionCapabilities,
    WorkerEvent, WorkerModelCapabilities, WorkerRuntimeFeatureConfiguration,
};
use tokio::io::{AsyncRead, AsyncWrite};

use crate::engine_backed_worker::generation::multi_slot::ActiveAutoregressiveSlots;
use crate::engine_backed_worker::load_announcement::load_engine_reporting_progress;
use crate::engine_backed_worker::runtime::command_inbox::WorkerCommandInbox;
use crate::engine_backed_worker::support::{ActiveWorkerRequest, WorkerRuntimeError};
use crate::engine_backed_worker::{EngineBackedWorker, LoadedModel, LoadedRuntime};
use crate::model_generation_processor::ModelGenerationProcessor;
use crate::{ImageGenerationEngine, InferenceEngine};

/// Loads the engine for the model the coming readiness event will announce.
async fn load_engine_before_readiness<Engine, WriteTransport>(
    engine: &mut Engine,
    ready_event: &WorkerEvent,
    event_writer: &mut ProtocolWriter<WriteTransport>,
) -> Result<crate::EngineLoadResult, WorkerRuntimeError>
where
    Engine: InferenceEngine,
    WriteTransport: AsyncWrite + Unpin,
{
    let loading_model_id = match ready_event {
        WorkerEvent::Ready { model_id, .. } => Some(model_id.as_str()),
        _ => None,
    };
    load_engine_reporting_progress(engine, loading_model_id, event_writer)
        .await?
        .map_err(initialization_failure)
}

fn initialization_failure(engine_error: crate::InferenceEngineError) -> WorkerRuntimeError {
    WorkerRuntimeError::InferenceEngineInitializationFailed {
        reason: engine_error.to_string(),
    }
}

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    /// Loads the engine, reports readiness, and serves commands until stdin closes.
    pub async fn run<ReadTransport, WriteTransport>(
        self,
        read_transport: ReadTransport,
        write_transport: WriteTransport,
    ) -> Result<(), WorkerRuntimeError>
    where
        ReadTransport: AsyncRead + Unpin + Send + 'static,
        WriteTransport: AsyncWrite + Unpin,
    {
        self.run_with_protocol(
            ProtocolReader::new(read_transport),
            ProtocolWriter::new(write_transport),
        )
        .await
    }

    /// Serves commands using already-created protocol transports.
    pub async fn run_with_protocol<ReadTransport, WriteTransport>(
        mut self,
        command_reader: ProtocolReader<ReadTransport>,
        event_writer: ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        ReadTransport: AsyncRead + Unpin + Send + 'static,
        WriteTransport: AsyncWrite + Unpin,
    {
        self.run_protocol_session(command_reader, event_writer)
            .await
    }

    /// Announces readiness and serves commands until the command stream closes,
    /// retaining `self` so tests can inspect settled post-session state.
    pub async fn run_protocol_session<ReadTransport, WriteTransport>(
        &mut self,
        command_reader: ProtocolReader<ReadTransport>,
        mut event_writer: ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        ReadTransport: AsyncRead + Unpin + Send + 'static,
        WriteTransport: AsyncWrite + Unpin,
    {
        // The runtime detaches for the announcement so the announce units
        // can take &mut self; it is reinstalled before any command is served.
        let mut loaded_runtime = self.loaded_runtime.take();
        match loaded_runtime.as_mut() {
            Some(LoadedRuntime::Autoregressive(loaded_model)) => {
                self.announce_autoregressive_readiness(loaded_model, &mut event_writer)
                    .await?;
            }
            Some(LoadedRuntime::Image(image_engine)) => {
                self.announce_image_readiness(image_engine, &mut event_writer)
                    .await?;
            }
            Some(
                forward_pass_runtime @ (LoadedRuntime::Embeddings(_)
                | LoadedRuntime::Decisions(_)
                | LoadedRuntime::Speech(_)
                | LoadedRuntime::Transcription(_)),
            ) => {
                self.announce_forward_pass_readiness(forward_pass_runtime, &mut event_writer)
                    .await?;
            }
            None => self.announce_idle_readiness(&mut event_writer).await?,
        }
        self.loaded_runtime = loaded_runtime;
        self.serve_protocol(command_reader, event_writer).await
    }

    /// Loads the autoregressive engine and announces readiness with the
    /// processor's ready event, the expert-mode fact, any pending runtime
    /// feature configuration, and the first memory/astro-ssd-prompt-cache samples.
    pub(in crate::engine_backed_worker) async fn announce_autoregressive_readiness<WriteTransport>(
        &mut self,
        loaded_model: &mut LoadedModel<Engines::Processor, Engines::Engine>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let ready_event = loaded_model.processor.ready_event();
        let engine_load_result =
            load_engine_before_readiness(&mut loaded_model.engine, &ready_event, event_writer)
                .await?;
        self.minimum_mlx_memory_ceiling_bytes =
            engine_load_result.minimum_mlx_memory_ceiling_bytes();
        self.engine_placement = engine_load_result
            .engine_placement()
            .or(self.engine_placement);
        self.parallel_slots_status = engine_load_result
            .parallel_slots_status()
            .cloned()
            .or_else(|| self.parallel_slots_status.clone());
        event_writer.send_event(&ready_event).await?;
        // The menu's expert-mode label must be reported fact from the moment readiness
        // is published. Without this event the label stays a daemon-side fallback
        // guess until the first generation starts, which mislabels paged loads.
        if let Some(expert_memory_mode) = engine_load_result.expert_memory_mode() {
            event_writer
                .send_event(&WorkerEvent::ExpertMemoryModeChanged { expert_memory_mode })
                .await?;
        }
        if let Some(worker_runtime_feature_configuration) =
            self.worker_runtime_feature_configuration()
        {
            event_writer
                .send_event(&WorkerEvent::RuntimeFeatureConfigurationApplied {
                    worker_runtime_feature_configuration,
                })
                .await?;
        }
        self.emit_mlx_memory_sample(MlxMemorySnapshotSource::ModelLoaded, event_writer)
            .await?;
        self.emit_astro_ssd_prompt_cache_stats_then_engine_statuses(
            event_writer,
            &engine_load_result.engine_status_events(),
        )
        .await
    }

    /// Loads the image engine and announces its readiness event and the
    /// first memory sample.
    async fn announce_image_readiness<WriteTransport>(
        &mut self,
        image_engine: &mut Engines::ImageEngine,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let image_load_result = image_engine.load().map_err(|failure_reason| {
            WorkerRuntimeError::InferenceEngineInitializationFailed {
                reason: format!("image engine initialization failed: {failure_reason:?}"),
            }
        })?;
        self.minimum_mlx_memory_ceiling_bytes =
            image_load_result.minimum_mlx_memory_ceiling_bytes();
        event_writer
            .send_event(&WorkerEvent::Ready {
                model_id: image_load_result.model_id().to_owned(),
                capabilities: WorkerModelCapabilities::image_generation(
                    image_load_result.capabilities().clone(),
                ),
            })
            .await?;
        self.emit_mlx_memory_sample(MlxMemorySnapshotSource::ModelLoaded, event_writer)
            .await
    }

    /// Loads the embeddings engine and announces its readiness event and the
    /// first memory sample.
    async fn announce_embeddings_readiness<WriteTransport>(
        &mut self,
        embedding_engine: &mut Engines::EmbeddingsEngine,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let embedding_load_result = embedding_engine.load().map_err(|failure_reason| {
            WorkerRuntimeError::InferenceEngineInitializationFailed {
                reason: format!("embedding engine initialization failed: {failure_reason:?}"),
            }
        })?;
        self.minimum_mlx_memory_ceiling_bytes =
            embedding_load_result.minimum_mlx_memory_ceiling_bytes();
        event_writer
            .send_event(&WorkerEvent::Ready {
                model_id: embedding_load_result.model_id().to_owned(),
                capabilities: WorkerModelCapabilities::embeddings(
                    *embedding_load_result.capabilities(),
                ),
            })
            .await?;
        self.emit_mlx_memory_sample(MlxMemorySnapshotSource::ModelLoaded, event_writer)
            .await
    }

    /// Loads and announces a runtime whose requests keep nothing between
    /// them: an embedding, decision or speech engine. Other runtimes are
    /// announced by their own arms, so they are left alone here.
    async fn announce_forward_pass_readiness<WriteTransport>(
        &mut self,
        forward_pass_runtime: &mut LoadedRuntimeOf<Engines>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        match forward_pass_runtime {
            LoadedRuntime::Embeddings(embedding_engine) => {
                self.announce_embeddings_readiness(embedding_engine, event_writer)
                    .await
            }
            LoadedRuntime::Decisions(decision_engine) => {
                self.announce_decisions_readiness(decision_engine, event_writer)
                    .await
            }
            LoadedRuntime::Transcription(_) => {
                self.announce_transcription_readiness(forward_pass_runtime, event_writer)
                    .await
            }
            other_runtime => {
                self.announce_speech_readiness(other_runtime, event_writer)
                    .await
            }
        }
    }

    /// Loads the decision engine and announces its readiness event and the
    /// first memory sample.
    async fn announce_decisions_readiness<WriteTransport>(
        &mut self,
        decision_engine: &mut Engines::DecisionsEngine,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let decision_load_result = match decision_engine.load() {
            Ok(decision_load_result) => decision_load_result,
            Err(load_failure) => {
                return Err(WorkerRuntimeError::InferenceEngineInitializationFailed {
                    reason: format!("decision engine initialization failed: {load_failure}"),
                });
            }
        };
        self.minimum_mlx_memory_ceiling_bytes = decision_engine.minimum_mlx_memory_ceiling_bytes();
        event_writer
            .send_event(&WorkerEvent::Ready {
                model_id: decision_load_result.model_id,
                capabilities: WorkerModelCapabilities::decisions(WorkerDecisionCapabilities {
                    maximum_tokens_per_question: decision_load_result.maximum_tokens_per_question,
                }),
            })
            .await?;
        self.emit_mlx_memory_sample(MlxMemorySnapshotSource::ModelLoaded, event_writer)
            .await
    }

    /// Announces the idle envelope: the worker serves no model yet, so only
    /// the memory ceilings and any pending runtime feature configuration
    /// are published.
    async fn announce_idle_readiness<WriteTransport>(
        &mut self,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        event_writer
            .send_event(&WorkerEvent::Idle {
                machine_mlx_memory_ceiling_bytes: self.machine_mlx_memory_ceiling_bytes,
                effective_mlx_memory_ceiling_bytes: self.effective_mlx_memory_ceiling_bytes,
                minimum_mlx_memory_ceiling_bytes: self.minimum_mlx_memory_ceiling_bytes,
                wired_residency_budget_bytes: self.wired_residency_budget_bytes,
            })
            .await?;
        if let Some(worker_runtime_feature_configuration) =
            self.worker_runtime_feature_configuration()
        {
            event_writer
                .send_event(&WorkerEvent::RuntimeFeatureConfigurationApplied {
                    worker_runtime_feature_configuration,
                })
                .await?;
        }
        Ok(())
    }

    pub(in crate::engine_backed_worker) fn worker_runtime_feature_configuration(
        &self,
    ) -> Option<WorkerRuntimeFeatureConfiguration> {
        self.worker_runtime_feature_configuration.clone()
    }

    async fn serve_protocol<ReadTransport, WriteTransport>(
        &mut self,
        command_reader: ProtocolReader<ReadTransport>,
        mut event_writer: ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        ReadTransport: AsyncRead + Unpin + Send + 'static,
        WriteTransport: AsyncWrite + Unpin,
    {
        let mut command_inbox = WorkerCommandInbox::spawn(command_reader);
        let mut active_request = None;
        loop {
            let Some(current_request) = active_request.take() else {
                let Some(worker_command) = self
                    .next_idle_command_preparing_neural_engine(
                        &mut command_inbox,
                        &mut event_writer,
                    )
                    .await?
                else {
                    return Ok(());
                };
                active_request = self
                    .serve_idle_command(worker_command, &mut command_inbox, &mut event_writer)
                    .await?;
                self.record_idle_command_outcome(&active_request);
                continue;
            };
            active_request = self
                .serve_active_request(current_request, &mut command_inbox, &mut event_writer)
                .await?;
            self.record_active_request_step_outcome(&active_request);
        }
    }

    fn record_idle_command_outcome(
        &mut self,
        active_request: &Option<ActiveWorkerRequest<RequestOutputOf<Engines>>>,
    ) {
        self.has_request_run_since_settling |= active_request.is_some();
        if matches!(active_request, Some(ActiveWorkerRequest::Autoregressive(_))) {
            self.agx_residency_keep_alive
                .record_activity(tokio::time::Instant::now());
        } else if !matches!(self.loaded_runtime, Some(LoadedRuntime::Autoregressive(_))) {
            self.agx_residency_keep_alive.clear();
        }
    }

    fn record_active_request_step_outcome(
        &mut self,
        active_request: &Option<ActiveWorkerRequest<RequestOutputOf<Engines>>>,
    ) {
        if active_request.is_none()
            && matches!(self.loaded_runtime, Some(LoadedRuntime::Autoregressive(_)))
        {
            self.agx_residency_keep_alive
                .record_activity(tokio::time::Instant::now());
        }
    }

    /// Runs one tick of multi-slot autoregressive serving via `multi_slot`.
    pub(in crate::engine_backed_worker) async fn serve_active_autoregressive_request<
        WriteTransport,
    >(
        &mut self,
        current_slots: Box<ActiveAutoregressiveSlots<RequestOutputOf<Engines>>>,
        command_inbox: &mut WorkerCommandInbox,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ActiveWorkerRequest<RequestOutputOf<Engines>>>, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        self.serve_active_autoregressive_slots(current_slots, command_inbox, event_writer)
            .await
    }
}
