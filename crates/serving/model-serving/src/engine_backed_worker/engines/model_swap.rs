//! Transactional typed runtime replacement for autoregressive and image models.

use crate::DecisionEngine as _;
use crate::EmbeddingEngine as _;
use crate::engine_backed_worker::worker_engines::{
    LoadedReplacementOf, LoadedRuntimeOf, ModelFactoryRuntimeOf, WorkerEngines,
};
use ipc_protocol::{
    ImageGenerationFailureReason, MlxMemorySnapshotSource, ProtocolWriter,
    WorkerDecisionCapabilities, WorkerEvent, WorkerModelCapabilities, WorkerModelConfiguration,
};
use tokio::io::AsyncWrite;

use crate::engine_backed_worker::load_announcement::load_engine_reporting_progress;
use crate::engine_backed_worker::support::{ModelFactory, ModelFactoryRuntime, WorkerRuntimeError};
use crate::engine_backed_worker::{EngineBackedWorker, LoadedModel, LoadedRuntime};
use crate::model_generation_processor::ModelGenerationProcessor;
use crate::{EnginePlacement, ImageGenerationEngine, InferenceEngine};

/// Loads the replacement engine, keeping the daemon informed. The failure text stays
/// generic on the wire; the specific cause goes to the log.
async fn load_replacement_engine<Engine, WriteTransport>(
    engine: &mut Engine,
    model_configuration: &WorkerModelConfiguration,
    event_writer: &mut ProtocolWriter<WriteTransport>,
) -> Result<crate::EngineLoadResult, WorkerRuntimeError>
where
    Engine: InferenceEngine,
    WriteTransport: AsyncWrite + Unpin,
{
    let load_outcome =
        load_engine_reporting_progress(engine, Some(model_configuration.model_id()), event_writer)
            .await?;
    match load_outcome {
        Ok(engine_load_result) => Ok(engine_load_result),
        Err(engine_error) => {
            tracing::error!(model_directory = ?model_configuration.model_id(), error = %engine_error, "model engine load failed after swap creation");
            Err(WorkerRuntimeError::ModelSwapFailed {
                model_load_failure_reason: ipc_protocol::ENGINE_INITIALIZATION_FAILED_REASON
                    .to_owned(),
            })
        }
    }
}

/// Emits paired timing boundaries for one model-swap phase only when the
/// factory has performance attribution enabled, mirroring the astro SSD prompt cache
/// clear attribution log. The two phases are the worker-level envelope around
/// the engine's own finer-grained attribution segments: factory creation
/// (model-family classification, artifact validation, tokenizer
/// initialization, engine selection and construction) and the engine load
/// (runtime initialization, safetensors mapping, tensor binding).
struct ModelSwapPhasePerformanceLog {
    operation: &'static str,
    model_id: Option<String>,
    started_at: Option<std::time::Instant>,
}

impl ModelSwapPhasePerformanceLog {
    fn start(is_enabled: bool, operation: &'static str, model_id: &str) -> Self {
        if !is_enabled {
            return Self {
                operation,
                model_id: None,
                started_at: None,
            };
        }
        tracing::info!(
            operation,
            phase = "start",
            model_id,
            "performance attribution operation started"
        );
        Self {
            operation,
            model_id: Some(model_id.to_owned()),
            started_at: Some(std::time::Instant::now()),
        }
    }
}

impl Drop for ModelSwapPhasePerformanceLog {
    fn drop(&mut self) {
        if let Some(started_at) = self.started_at {
            tracing::info!(
                operation = self.operation,
                phase = "end",
                elapsed_millis = started_at.elapsed().as_millis(),
                model_id = self.model_id.as_deref(),
                "performance attribution operation completed"
            );
        }
    }
}

// The struct lives at module scope: an impl block cannot contain items.
/// One replacement runtime fully loaded: the runtime itself, the
/// ModelSwapped event to publish, the ceiling it enforces, and the
/// autoregressive facts the worker state records.
pub(in crate::engine_backed_worker) struct LoadedReplacement<Engines: WorkerEngines> {
    pub(in crate::engine_backed_worker) replacement_runtime: LoadedRuntimeOf<Engines>,
    pub(in crate::engine_backed_worker) model_swapped_event: WorkerEvent,
    pub(in crate::engine_backed_worker) minimum_mlx_memory_ceiling_bytes: u64,
    pub(in crate::engine_backed_worker) runtime_configuration:
        ipc_protocol::WorkerLoadedModelRuntimeConfiguration,
    pub(in crate::engine_backed_worker) engine_placement: Option<EnginePlacement>,
    /// The statuses a load announces last; empty for runtimes that report
    /// neither a Neural Engine nor a drafter.
    pub(in crate::engine_backed_worker) load_status_events: LoadStatusEvents,
}

impl<Engines: WorkerEngines> LoadedReplacement<Engines> {
    pub(in crate::engine_backed_worker) fn helper_model(
        replacement_runtime: LoadedRuntimeOf<Engines>,
        model_id: String,
        capabilities: WorkerModelCapabilities,
        minimum_mlx_memory_ceiling_bytes: u64,
        model_configuration: &WorkerModelConfiguration,
    ) -> Self {
        Self {
            replacement_runtime,
            model_swapped_event: WorkerEvent::ModelSwapped {
                model_id,
                capabilities,
                expert_memory_mode: None,
                minimum_mlx_memory_ceiling_bytes,
            },
            minimum_mlx_memory_ceiling_bytes,
            runtime_configuration: model_configuration.runtime_configuration(),
            engine_placement: None,
            load_status_events: LoadStatusEvents::default(),
        }
    }
}

/// The events a model load announces after its configuration: what the
/// Neural Engine prefill is doing, what the engine found for a drafter and
/// what its custom kernels' probes decided, each only when the engine has one.
#[derive(Default)]
pub(in crate::engine_backed_worker) struct LoadStatusEvents {
    pub(in crate::engine_backed_worker) engine_status_events: Vec<WorkerEvent>,
}

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    pub(in crate::engine_backed_worker) async fn swap_model<WriteTransport>(
        &mut self,
        model_directory: &str,
        model_configuration: WorkerModelConfiguration,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        if self.model_factory.is_none() {
            return Err(WorkerRuntimeError::ModelSwapFailed {
                model_load_failure_reason: "model swapping is unavailable".to_owned(),
            });
        }
        tracing::info!(
            model_directory,
            model_id = model_configuration.model_id(),
            "starting model swap"
        );
        let requested_runtime_config = model_configuration.runtime_configuration();
        if let Some(prewarmed_or_parked) = self
            .take_parked_or_in_flight_zero_gpu_replacement(
                model_directory,
                &requested_runtime_config,
            )
            .await
        {
            self.release_or_park_before_swap_load();
            self.record_active_zero_gpu_metadata_if_applicable(
                model_directory,
                &prewarmed_or_parked,
            );
            return self
                .install_loaded_replacement(prewarmed_or_parked, &model_configuration, event_writer)
                .await;
        }
        let model_factory = self.model_factory.as_ref().expect("model factory checked");
        let performance_attribution_enabled = model_factory.performance_attribution_enabled();
        let factory_runtime = {
            let _factory_create_attribution = ModelSwapPhasePerformanceLog::start(
                performance_attribution_enabled,
                "model_swap_factory_create",
                model_configuration.model_id(),
            );
            model_factory
                .create(model_directory, model_configuration.clone())
                .await
                .map_err(
                    |model_load_failure_reason| WorkerRuntimeError::ModelSwapFailed {
                        model_load_failure_reason,
                    },
                )?
        };

        if !factory_runtime_matches_configuration::<Engines>(&factory_runtime, &model_configuration)
        {
            return Err(WorkerRuntimeError::ModelSwapFailed {
                model_load_failure_reason:
                    "model factory returned a runtime for the wrong modality".to_owned(),
            });
        }
        self.release_or_park_before_swap_load();
        let replacement = self
            .load_replacement_runtime(factory_runtime, &model_configuration, event_writer)
            .await?;
        self.record_active_zero_gpu_metadata_if_applicable(model_directory, &replacement);
        self.install_loaded_replacement(replacement, &model_configuration, event_writer)
            .await
    }

    async fn take_parked_or_in_flight_zero_gpu_replacement(
        &mut self,
        model_directory: &str,
        runtime_configuration: &ipc_protocol::WorkerLoadedModelRuntimeConfiguration,
    ) -> Option<LoadedReplacementOf<Engines>> {
        self.poll_completed_zero_gpu_preload();
        if let Some(parked) =
            self.take_matching_parked_zero_gpu_replacement(model_directory, runtime_configuration)
        {
            return Some(parked);
        }
        self.take_matching_in_flight_zero_gpu_preload(model_directory, runtime_configuration)
            .await
    }

    fn release_or_park_before_swap_load(&mut self) {
        // Creation and modality validation preserve the prior runtime on a rejected selection.
        // Once validated, release co-resident audio helpers and park any eligible outgoing
        // zero-GPU Neural Engine runtime into the bounded LRU pool across both MLX and ANE swaps.
        self.agx_residency_keep_alive.clear();
        self.coresident_audio_helpers.clear();
        let outgoing_runtime = self.loaded_runtime.take();
        self.park_outgoing_zero_gpu_runtime_if_eligible(outgoing_runtime);
    }

    async fn install_loaded_replacement<WriteTransport>(
        &mut self,
        replacement: LoadedReplacementOf<Engines>,
        model_configuration: &WorkerModelConfiguration,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let LoadedReplacement {
            replacement_runtime,
            model_swapped_event,
            minimum_mlx_memory_ceiling_bytes,
            runtime_configuration,
            engine_placement,
            load_status_events,
        } = replacement;
        self.loaded_runtime = Some(replacement_runtime);
        self.minimum_mlx_memory_ceiling_bytes = minimum_mlx_memory_ceiling_bytes;
        let floor_raise_event = self.serve_loaded_model_at_its_floor_when_allowed().await;
        self.engine_placement = engine_placement;
        tracing::info!(
            model_id = model_configuration.model_id(),
            engine_placement = self.engine_placement.map_or(
                "no_autoregressive_engine",
                crate::EnginePlacement::log_label
            ),
            "engine placement recorded after model swap"
        );
        event_writer.send_event(&model_swapped_event).await?;
        if let Some(mut worker_runtime_feature_configuration) =
            self.worker_runtime_feature_configuration()
        {
            worker_runtime_feature_configuration.loaded_model = Some(runtime_configuration);
            event_writer
                .send_event(&WorkerEvent::RuntimeFeatureConfigurationApplied {
                    worker_runtime_feature_configuration,
                })
                .await?;
        }
        self.emit_mlx_memory_sample(MlxMemorySnapshotSource::ModelLoaded, event_writer)
            .await?;
        announce_floor_raise(floor_raise_event, event_writer).await?;
        self.emit_astro_ssd_prompt_cache_stats_then_engine_statuses(
            event_writer,
            &load_status_events.engine_status_events,
        )
        .await
    }

    /// Loads whichever replacement runtime the factory produced: the
    /// autoregressive engine loads under attribution while the image and
    /// embedding engines load synchronously with identity verification.
    async fn load_replacement_runtime<WriteTransport>(
        &self,
        factory_runtime: ModelFactoryRuntimeOf<Engines>,
        model_configuration: &WorkerModelConfiguration,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<LoadedReplacementOf<Engines>, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        match factory_runtime {
            ModelFactoryRuntime::Autoregressive {
                processor,
                engine,
                engine_placement,
            } => {
                self.load_autoregressive_replacement(
                    processor,
                    engine,
                    engine_placement,
                    model_configuration,
                    event_writer,
                )
                .await
            }
            ModelFactoryRuntime::Image(image_engine) => {
                self.load_image_replacement(image_engine, model_configuration)
                    .await
            }
            single_shot_runtime @ (ModelFactoryRuntime::Embeddings(_)
            | ModelFactoryRuntime::Decisions(_)
            | ModelFactoryRuntime::Speech(_)
            | ModelFactoryRuntime::Transcription(_)) => {
                self.load_single_shot_replacement(single_shot_runtime, model_configuration)
                    .await
            }
        }
    }

    /// Loads a replacement whose requests keep nothing between them: a
    /// decision, embedding, speech, or transcription engine.
    async fn load_single_shot_replacement(
        &self,
        single_shot_runtime: ModelFactoryRuntimeOf<Engines>,
        model_configuration: &WorkerModelConfiguration,
    ) -> Result<LoadedReplacementOf<Engines>, WorkerRuntimeError> {
        match single_shot_runtime {
            ModelFactoryRuntime::Decisions(decision_engine) => {
                self.load_decision_replacement(decision_engine, model_configuration)
            }
            ModelFactoryRuntime::Embeddings(embedding_engine) => {
                self.load_embedding_replacement(embedding_engine, model_configuration)
                    .await
            }
            transcription_runtime @ ModelFactoryRuntime::Transcription(_) => {
                self.load_transcription_replacement(transcription_runtime, model_configuration)
            }
            other_runtime => self.load_speech_replacement(other_runtime, model_configuration),
        }
    }

    /// Loads the autoregressive replacement: the engine load is attributed, its
    /// ready event is derived from the processor, and the startup residency
    /// facts carry into the worker state.
    async fn load_autoregressive_replacement<WriteTransport>(
        &self,
        processor: Engines::Processor,
        engine: Engines::Engine,
        engine_placement: EnginePlacement,
        model_configuration: &WorkerModelConfiguration,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<LoadedReplacementOf<Engines>, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let mut replacement_model = LoadedModel { processor, engine };
        let engine_load_result = load_replacement_engine(
            &mut replacement_model.engine,
            model_configuration,
            event_writer,
        )
        .await?;
        let minimum = engine_load_result.minimum_mlx_memory_ceiling_bytes();
        let event = model_swapped_from_ready_event(
            replacement_model.processor.ready_event(),
            engine_load_result.expert_memory_mode(),
            minimum,
        )?;
        let runtime_configuration = model_configuration.runtime_configuration();
        Ok(LoadedReplacement {
            replacement_runtime: LoadedRuntime::Autoregressive(replacement_model),
            model_swapped_event: event,
            minimum_mlx_memory_ceiling_bytes: minimum,
            runtime_configuration,
            engine_placement: Some(engine_placement),
            load_status_events: LoadStatusEvents {
                engine_status_events: engine_load_result.engine_status_events(),
            },
        })
    }

    /// Loads the image replacement and verifies the loaded identity matches the
    /// selected model.
    async fn load_image_replacement(
        &self,
        mut image_engine: Engines::ImageEngine,
        model_configuration: &WorkerModelConfiguration,
    ) -> Result<LoadedReplacementOf<Engines>, WorkerRuntimeError> {
        let image_load_result = image_engine.load().map_err(|failure_reason| {
                tracing::error!(model_directory = ?model_configuration.model_id(), reason = ?failure_reason, "image engine load failed after swap creation");
                WorkerRuntimeError::ModelSwapFailed {
                    model_load_failure_reason: bounded_image_engine_load_failure(failure_reason),
                }
            })?;
        if image_load_result.model_id() != model_configuration.model_id() {
            return Err(WorkerRuntimeError::ModelSwapFailed {
                model_load_failure_reason:
                    "loaded image identity does not match the selected model".to_owned(),
            });
        }
        let minimum = image_load_result.minimum_mlx_memory_ceiling_bytes();
        let event = WorkerEvent::ModelSwapped {
            model_id: image_load_result.model_id().to_owned(),
            capabilities: WorkerModelCapabilities::image_generation(
                image_load_result.capabilities().clone(),
            ),
            expert_memory_mode: None,
            minimum_mlx_memory_ceiling_bytes: minimum,
        };
        Ok(LoadedReplacement {
            replacement_runtime: LoadedRuntime::Image(image_engine),
            model_swapped_event: event,
            minimum_mlx_memory_ceiling_bytes: minimum,
            runtime_configuration: model_configuration.runtime_configuration(),
            // No autoregressive engine is loaded, so there is no placement.
            engine_placement: None,
            load_status_events: LoadStatusEvents::default(),
        })
    }

    /// Loads the embeddings replacement and verifies the loaded identity matches
    /// the selected model.
    async fn load_embedding_replacement(
        &self,
        mut embedding_engine: Engines::EmbeddingsEngine,
        model_configuration: &WorkerModelConfiguration,
    ) -> Result<LoadedReplacementOf<Engines>, WorkerRuntimeError> {
        let embedding_load_result = embedding_engine.load().map_err(|failure_reason| {
                tracing::error!(model_directory = ?model_configuration.model_id(), reason = ?failure_reason, "embedding engine load failed after swap creation");
                WorkerRuntimeError::ModelSwapFailed {
                    model_load_failure_reason: bounded_embedding_engine_load_failure(failure_reason),
                }
            })?;
        if embedding_load_result.model_id() != model_configuration.model_id() {
            return Err(WorkerRuntimeError::ModelSwapFailed {
                model_load_failure_reason:
                    "loaded embedding identity does not match the selected model".to_owned(),
            });
        }
        let minimum = embedding_load_result.minimum_mlx_memory_ceiling_bytes();
        let event = WorkerEvent::ModelSwapped {
            model_id: embedding_load_result.model_id().to_owned(),
            capabilities: WorkerModelCapabilities::embeddings(
                *embedding_load_result.capabilities(),
            ),
            expert_memory_mode: None,
            minimum_mlx_memory_ceiling_bytes: minimum,
        };
        Ok(LoadedReplacement {
            replacement_runtime: LoadedRuntime::Embeddings(embedding_engine),
            model_swapped_event: event,
            minimum_mlx_memory_ceiling_bytes: minimum,
            runtime_configuration: model_configuration.runtime_configuration(),
            // No autoregressive engine is loaded, so there is no placement.
            engine_placement: None,
            load_status_events: LoadStatusEvents::default(),
        })
    }

    /// Loads the decision replacement and builds its swapped event.
    fn load_decision_replacement(
        &self,
        mut decision_engine: Engines::DecisionsEngine,
        model_configuration: &WorkerModelConfiguration,
    ) -> Result<LoadedReplacementOf<Engines>, WorkerRuntimeError> {
        let decision_load_result = match decision_engine.load() {
            Ok(decision_load_result) => decision_load_result,
            Err(load_failure) => {
                tracing::error!(model_directory = ?model_configuration.model_id(), reason = ?load_failure, "decision engine load failed after swap creation");
                return Err(WorkerRuntimeError::ModelSwapFailed {
                    model_load_failure_reason: bounded_decision_engine_load_failure(&load_failure),
                });
            }
        };
        if decision_load_result.model_id != model_configuration.model_id() {
            return Err(WorkerRuntimeError::ModelSwapFailed {
                model_load_failure_reason:
                    "loaded decision model identity does not match the selected model".to_owned(),
            });
        }
        let minimum = decision_engine.minimum_mlx_memory_ceiling_bytes();
        let event = WorkerEvent::ModelSwapped {
            model_id: decision_load_result.model_id,
            capabilities: WorkerModelCapabilities::decisions(WorkerDecisionCapabilities {
                maximum_tokens_per_question: decision_load_result.maximum_tokens_per_question,
            }),
            expert_memory_mode: None,
            minimum_mlx_memory_ceiling_bytes: minimum,
        };
        Ok(LoadedReplacement {
            replacement_runtime: LoadedRuntime::Decisions(decision_engine),
            model_swapped_event: event,
            minimum_mlx_memory_ceiling_bytes: minimum,
            runtime_configuration: model_configuration.runtime_configuration(),
            // No autoregressive engine is loaded, so there is no placement.
            engine_placement: None,
            load_status_events: LoadStatusEvents::default(),
        })
    }
}

/// A load failure cut to the length the model-swap event carries.
fn bounded_decision_engine_load_failure(
    load_failure: &decision_contract::DecisionFailure,
) -> String {
    load_failure.to_string().chars().take(256).collect()
}

fn bounded_image_engine_load_failure(failure_reason: ImageGenerationFailureReason) -> String {
    let failure_detail = match failure_reason {
        ImageGenerationFailureReason::InvalidRequest { reason }
        | ImageGenerationFailureReason::EncodingFailed { reason }
        | ImageGenerationFailureReason::FatalExecution { reason } => reason,
        ImageGenerationFailureReason::ModelDoesNotSupportImageGeneration => {
            "the selected model does not support image generation".to_owned()
        }
        ImageGenerationFailureReason::EngineBusy => "the image engine is busy".to_owned(),
        ImageGenerationFailureReason::Cancelled => "image engine loading was cancelled".to_owned(),
    };
    format!("image engine initialization failed: {failure_detail}")
        .chars()
        .take(512)
        .collect()
}

fn bounded_embedding_engine_load_failure(
    failure_reason: ipc_protocol::EmbeddingsFailureReason,
) -> String {
    let failure_detail = match failure_reason {
        ipc_protocol::EmbeddingsFailureReason::InvalidRequest { reason }
        | ipc_protocol::EmbeddingsFailureReason::FatalExecution { reason } => reason,
        ipc_protocol::EmbeddingsFailureReason::MalformedModelOutput => {
            "the embedding engine produced a malformed output".to_owned()
        }
        ipc_protocol::EmbeddingsFailureReason::ContextLengthExceeded {
            actual_total_context_tokens,
            maximum_context_tokens,
        } => format!(
            "embedding input has {actual_total_context_tokens} tokens, exceeding the {maximum_context_tokens}-token encoder context"
        ),
        ipc_protocol::EmbeddingsFailureReason::EngineBusy => {
            "the embedding engine is busy".to_owned()
        }
    };
    format!("embedding engine initialization failed: {failure_detail}")
        .chars()
        .take(512)
        .collect()
}

pub(in crate::engine_backed_worker) fn factory_runtime_matches_configuration<
    Engines: WorkerEngines,
>(
    factory_runtime: &ModelFactoryRuntimeOf<Engines>,
    model_configuration: &WorkerModelConfiguration,
) -> bool {
    // Exhaustive on the runtime, so a new model kind cannot be forgotten
    // here the way the speech pair once was.
    config::exhaustive_table!(factory_runtime, {
        ModelFactoryRuntime::Autoregressive =>
            matches!(model_configuration, WorkerModelConfiguration::Autoregressive(_)),
        ModelFactoryRuntime::Image => matches!(
            model_configuration,
            WorkerModelConfiguration::ImageGeneration(_)
        ),
        ModelFactoryRuntime::Embeddings =>
            matches!(model_configuration, WorkerModelConfiguration::Embeddings(_)),
        ModelFactoryRuntime::Decisions =>
            matches!(model_configuration, WorkerModelConfiguration::Decisions(_)),
        ModelFactoryRuntime::Speech =>
            matches!(model_configuration, WorkerModelConfiguration::Speech(_)),
        ModelFactoryRuntime::Transcription =>
            matches!(model_configuration, WorkerModelConfiguration::Transcription(_)),
    })
}

pub(in crate::engine_backed_worker) fn model_swapped_from_ready_event(
    ready_event: WorkerEvent,
    expert_memory_mode: Option<ipc_protocol::ExpertMemoryMode>,
    minimum_mlx_memory_ceiling_bytes: u64,
) -> Result<WorkerEvent, WorkerRuntimeError> {
    match ready_event {
        WorkerEvent::Ready {
            model_id,
            capabilities,
        } => Ok(WorkerEvent::ModelSwapped {
            model_id,
            capabilities,
            expert_memory_mode,
            minimum_mlx_memory_ceiling_bytes,
        }),
        other_event => {
            tracing::error!(
                ?other_event,
                "expected Ready event from new processor after swap"
            );
            Err(WorkerRuntimeError::ModelSwapFailed {
                model_load_failure_reason: "model processor did not become ready".to_owned(),
            })
        }
    }
}

/// Tells the daemon the ceiling a freshly loaded model was raised to (#1902),
/// after the swap itself is announced, so status never shows a ceiling below
/// the model's reported floor.
async fn announce_floor_raise<WriteTransport>(
    floor_raise_event: Option<WorkerEvent>,
    event_writer: &mut ProtocolWriter<WriteTransport>,
) -> Result<(), WorkerRuntimeError>
where
    WriteTransport: AsyncWrite + Unpin,
{
    let Some(floor_raise_event) = floor_raise_event else {
        return Ok(());
    };
    event_writer.send_event(&floor_raise_event).await?;
    Ok(())
}
