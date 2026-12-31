//! Shared scaffolding for the daemon IPC integration suites: a stub executor
//! double, service startup, and the per-test instance state directory.

#![allow(dead_code)]

use std::{
    collections::HashMap,
    future::Future,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{Arc, Mutex, RwLock, atomic::AtomicU64},
    time::Duration,
};

use astronomical_daemon::{
    ChatGenerationExecutor, ChatGenerationStreamEvent, DaemonIpcGenerationContext,
    DaemonIpcService, DaemonPerformanceAttributionLog, DecisionsExecutionError, DecisionsOutput,
    EmbeddingsExecutionError, EmbeddingsOutput, GenerationStartError,
    ImageGenerationExecutionError, ImageGenerationOutput, ResolvedRuntimeConfig,
    RuntimeModelGenerationDefaults, RuntimeModelPolicy, SpeechExecutionError, SpeechOutput,
    WorkerHealthSnapshot, WorkerRequestExecutor, start_daemon_ipc_service,
};
use config::{
    AstroSsdPromptCacheConfig, AstronomicalInstancePaths, AstronomicalRuntimeInstance,
    ChatModelCapabilities as DiscoveredChatModelCapabilities, DiscoveredModel,
    ImageGenerationCapabilities, LogLevel, LoggingConfig, ModelCapabilities,
};
use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationCompletionReason, ChatGenerationSettings, ChatMessage,
    ChatModelCapabilities, DaemonRequest, DecisionsCommand, EmbeddingsCommand,
    ImageGenerationCommand, SpeechCommand, WorkerAutoregressiveModelConfiguration,
    WorkerModelConfiguration,
};
use tokio::{sync::mpsc, time::timeout};

pub(crate) const HANDSHAKE_TEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Numbers every state folder this test process creates. The clock did not
/// keep names apart: two tests with the same name that started in the same
/// clock tick shared a folder, and the second daemon failed to bind its socket
/// (`AddrInUse`).
static STATE_DIRECTORY_SEQUENCE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// The process id and a per-process sequence number name a folder no other
/// running test can share, and the name stays short because the daemon's socket
/// lives inside it: a Unix socket path must fit in about a hundred bytes, and a
/// clock value beside the sequence number pushed the longer test names over. A
/// folder left by
/// an earlier run whose process id was reused is removed first, so the folder
/// is always fresh.
pub(crate) fn fresh_instance_state_directory(test_name: &str) -> PathBuf {
    let directory_sequence_number =
        STATE_DIRECTORY_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let state_directory = std::env::temp_dir().join(format!(
        "ast-dipc-{}-{directory_sequence_number}-{test_name}",
        std::process::id()
    ));
    remove_leftover_state_directory(&state_directory);
    std::fs::create_dir_all(&state_directory)
        .expect("the instance state directory should be creatable");
    state_directory
}

fn remove_leftover_state_directory(state_directory: &Path) {
    if state_directory.exists() {
        std::fs::remove_dir_all(state_directory)
            .expect("a state folder left by an earlier run should be removable");
    }
}

pub(crate) fn disabled_daemon_attribution_log(
    state_directory: &Path,
) -> DaemonPerformanceAttributionLog {
    DaemonPerformanceAttributionLog::open(state_directory, false)
        .expect("the disabled attribution log should open without writing")
}

pub(crate) fn unavailable_generation_context() -> DaemonIpcGenerationContext {
    DaemonIpcGenerationContext {
        executor: Arc::new(astronomical_daemon::WorkerHandle::unavailable()),
        reloadable_config: None,
        next_chat_request_id: Arc::new(AtomicU64::new(1)),
        download_catalog: bundled_test_download_catalog(),
        library_download_coordinator: None,
        instance_paths: AstronomicalInstancePaths::for_state_directory(
            std::env::temp_dir().join("ast-dipc-no-instance"),
            AstronomicalRuntimeInstance::Development,
        ),
        worker_control: None,
        client_activity_monitor: None,
    }
}

/// The bundled release catalog loaded once per call; integration tests never run
/// a download coordinator, so the coordinator field stays `None`.
pub(crate) fn bundled_test_download_catalog() -> Arc<astronomical_daemon::DownloadCatalog> {
    Arc::new(
        astronomical_daemon::DownloadCatalog::load_bundled()
            .expect("the bundled release catalog should load in tests"),
    )
}

/// A discovered chat model whose identity and policy catalog entry are the
/// same id, as the resolver publishes them for a locally installed model.
pub(crate) fn ipc_chat_discovered_model(model_id: &str) -> DiscoveredModel {
    DiscoveredModel {
        model_id: model_id.to_owned(),
        provider_model_id: None,
        model_family: config::QWEN3_5_MODEL_FAMILY,
        revision: "ipc-test-revision".to_owned(),
        model_directory: PathBuf::from(format!("/tmp/models/{model_id}")),
        capabilities: ModelCapabilities::Chat(DiscoveredChatModelCapabilities {
            context_window: 2_048,
            max_input_tokens: 1_024,
            max_output_tokens: 256,
            supports_vision: false,
            supports_reasoning: false,
            supports_tool_calls: false,
            reasoning_efforts: Vec::new(),
            default_reasoning_effort: None,
        }),
        license: None,
        model_size_bytes: 1_000_000_000,
    }
}

/// A resolved runtime config carrying the given discovered models and policy
/// catalog keys, for daemon-IPC journeys that gate on the model catalog.
pub(crate) fn ipc_runtime_config(
    discovered_models: Vec<DiscoveredModel>,
    catalog_model_ids: &[&str],
) -> ResolvedRuntimeConfig {
    let model_policy_catalog: HashMap<String, RuntimeModelPolicy> = catalog_model_ids
        .iter()
        .map(|model_id| {
            (
                (*model_id).to_owned(),
                RuntimeModelPolicy {
                    model_directory: PathBuf::from(format!("/tmp/models/{model_id}")),
                    generation_defaults: RuntimeModelGenerationDefaults {
                        maximum_output_tokens: None,
                        temperature_thousandths: None,
                        top_p_thousandths: None,
                        repetition_penalty_thousandths: None,
                    },
                    configured_maximum_context_tokens: None,
                    default_maximum_context_tokens: 8_192,
                    configured_chunking_fields: Default::default(),
                    worker_model_configuration: WorkerModelConfiguration::Autoregressive(
                        WorkerAutoregressiveModelConfiguration {
                            model_id: (*model_id).to_owned(),
                            maximum_context_tokens: 8_192,
                            maximum_output_tokens: 4_096,
                            chunking: crate::support::worker_chunking_with_prompt_chunk_tokens(
                                2_048, 2_048,
                            ),
                        },
                    ),
                },
            )
        })
        .collect();
    ResolvedRuntimeConfig {
        neural_engine_program_directory: "neural-engine-programs".into(),
        configuration_generation:
            "1111111111111111111111111111111111111111111111111111111111111111".to_owned(),
        worker_executable_path: PathBuf::from("/tmp/astronomical-inference-worker"),
        discovered_models,
        model_discovery_diagnostics: Vec::new(),
        configured_model_directories: Vec::new(),
        model_policy_catalog: Arc::new(model_policy_catalog),
        unmatched_model_config_ids: Vec::new(),
        maximum_mlx_memory_bytes: None,
        parallel_slots: None,
        astro_ssd_prompt_cache_enabled: true,
        configured_astro_ssd_prompt_cache_enabled: None,
        metal_residency_refresh_enabled: false,
        idle_model_unload_seconds: 0,
        menu_bar_shows_progress_and_speed: false,
        menu_bar_shows_technical_details: false,
        global_neural_engine_prefill_mode: config::DEFAULT_NEURAL_ENGINE_PREFILL_MODE.to_owned(),
        skill_settings: Default::default(),
        configured_astro_ssd_prompt_cache_maximum_size_bytes: None,
        performance_attribution_enabled: false,
        astro_ssd_prompt_cache_config: AstroSsdPromptCacheConfig::new(
            PathBuf::from("/tmp/astro-ssd-prompt-cache"),
            1_000_000_000,
        ),
        bind_address: "127.0.0.1:6733".to_owned(),
        logging_config: LoggingConfig::new(
            PathBuf::from("/tmp/astronomical-logs"),
            LogLevel::Warn,
            7,
        ),
    }
}

/// Executor double standing in for the real worker: it reports a fixed health
/// snapshot and replays a fixed stream of events for every chat request.
pub(crate) struct StubGenerationExecutor {
    pub(crate) health_snapshot: WorkerHealthSnapshot,
    pub(crate) stream_events: Vec<ChatGenerationStreamEvent>,
    pub(crate) received_commands: Mutex<Vec<ChatGenerationCommand>>,
    /// Present when the stub should serve embeddings requests.
    pub(crate) embeddings_output: Option<Result<EmbeddingsOutput, EmbeddingsExecutionError>>,
    pub(crate) received_embeddings_commands: Mutex<Vec<EmbeddingsCommand>>,
    /// Present when the stub should serve decision requests.
    pub(crate) decisions_output: Option<Result<DecisionsOutput, DecisionsExecutionError>>,
    pub(crate) received_decisions_commands: Mutex<Vec<DecisionsCommand>>,
    /// Present when the stub should serve speech requests.
    pub(crate) speech_output: Option<Result<SpeechOutput, SpeechExecutionError>>,
    pub(crate) received_speech_commands: Mutex<Vec<SpeechCommand>>,
    /// Present when the stub should serve image requests.
    pub(crate) image_output: Option<Result<ImageGenerationOutput, ImageGenerationExecutionError>>,
    /// Every image command the daemon admitted to the executor; a request the
    /// daemon rejected before admission never appears here.
    pub(crate) received_image_commands: Mutex<Vec<ImageGenerationCommand>>,
}

impl StubGenerationExecutor {
    /// A stub that reports `health_snapshot`, streams nothing and serves no
    /// embeddings, decisions, speech or image requests; tests set only the
    /// fields their journey needs on top of it.
    pub(crate) fn with_health_snapshot(health_snapshot: WorkerHealthSnapshot) -> Self {
        Self {
            health_snapshot,
            stream_events: Vec::new(),
            received_commands: Mutex::new(Vec::new()),
            embeddings_output: None,
            received_embeddings_commands: Mutex::new(Vec::new()),
            decisions_output: None,
            received_decisions_commands: Mutex::new(Vec::new()),
            speech_output: None,
            received_speech_commands: Mutex::new(Vec::new()),
            image_output: None,
            received_image_commands: Mutex::new(Vec::new()),
        }
    }

    /// An owned snapshot of the logged chat commands. Returning a snapshot
    /// instead of sharing the guard keeps `MutexGuard` values out of scopes
    /// that await, which `clippy::await_holding_lock` rightly flags in tests
    /// as much as in production code.
    pub(crate) fn logged_commands(&self) -> Vec<ChatGenerationCommand> {
        self.received_commands
            .lock()
            .expect("the stub command log lock should not be poisoned")
            .clone()
    }

    /// An owned snapshot of the logged image commands, for the same
    /// guard-free assertions as `logged_commands`.
    pub(crate) fn logged_image_commands(&self) -> Vec<ImageGenerationCommand> {
        self.received_image_commands
            .lock()
            .expect("the stub image command log lock should not be poisoned")
            .clone()
    }

    /// An owned snapshot of the logged decisions commands, for the same
    /// guard-free assertions as `logged_commands`.
    pub(crate) fn logged_speech_commands(&self) -> Vec<SpeechCommand> {
        self.received_speech_commands
            .lock()
            .expect("the stub speech command log lock should not be poisoned")
            .clone()
    }

    pub(crate) fn logged_decisions_commands(&self) -> Vec<DecisionsCommand> {
        self.received_decisions_commands
            .lock()
            .expect("the stub decisions command log lock should not be poisoned")
            .clone()
    }

    /// An owned snapshot of the logged embeddings commands, for the same
    /// guard-free assertions as `logged_commands`.
    pub(crate) fn logged_embeddings_commands(&self) -> Vec<EmbeddingsCommand> {
        self.received_embeddings_commands
            .lock()
            .expect("the stub embeddings command log lock should not be poisoned")
            .clone()
    }
}

impl ChatGenerationExecutor for StubGenerationExecutor {
    fn start_chat_generation(
        &self,
        generation_command: ChatGenerationCommand,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = Result<
                        mpsc::Receiver<ChatGenerationStreamEvent>,
                        GenerationStartError,
                    >,
                > + Send
                + '_,
        >,
    > {
        self.received_commands
            .lock()
            .expect("the stub command log lock should not be poisoned")
            .push(generation_command.clone());
        let stream_events = self.stream_events.clone();
        Box::pin(async move {
            let (stream_event_sender, stream_event_receiver) = mpsc::channel(8);
            tokio::spawn(async move {
                for stream_event in stream_events {
                    let _ = stream_event_sender.send(stream_event).await;
                }
            });
            Ok(stream_event_receiver)
        })
    }

    fn worker_health_snapshot(&self) -> WorkerHealthSnapshot {
        self.health_snapshot.clone()
    }
}

impl WorkerRequestExecutor for StubGenerationExecutor {
    fn start_image_generation(
        &self,
        image_generation_command: ImageGenerationCommand,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = Result<
                        mpsc::Receiver<
                            Result<ImageGenerationOutput, ImageGenerationExecutionError>,
                        >,
                        GenerationStartError,
                    >,
                > + Send
                + '_,
        >,
    > {
        self.received_image_commands
            .lock()
            .expect("the stub image command log lock should not be poisoned")
            .push(image_generation_command);
        let image_output = self.image_output.clone();
        Box::pin(async move {
            let Some(image_output) = image_output else {
                return Err(GenerationStartError::WorkerUnavailable);
            };
            let (image_result_sender, image_result_receiver) = mpsc::channel(1);
            tokio::spawn(async move {
                let _ = image_result_sender.send(image_output).await;
            });
            Ok(image_result_receiver)
        })
    }

    fn start_embeddings_generation(
        &self,
        embeddings_command: EmbeddingsCommand,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = Result<
                        mpsc::Receiver<Result<EmbeddingsOutput, EmbeddingsExecutionError>>,
                        GenerationStartError,
                    >,
                > + Send
                + '_,
        >,
    > {
        self.received_embeddings_commands
            .lock()
            .expect("the stub embeddings command log lock should not be poisoned")
            .push(embeddings_command.clone());
        let embeddings_output = self.embeddings_output.clone();
        Box::pin(async move {
            let Some(embeddings_output) = embeddings_output else {
                return Err(GenerationStartError::WorkerUnavailable);
            };
            let (embeddings_result_sender, embeddings_result_receiver) = mpsc::channel(1);
            tokio::spawn(async move {
                let _ = embeddings_result_sender.send(embeddings_output).await;
            });
            Ok(embeddings_result_receiver)
        })
    }

    fn start_decisions_generation(
        &self,
        decisions_command: DecisionsCommand,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = Result<
                        mpsc::Receiver<Result<DecisionsOutput, DecisionsExecutionError>>,
                        GenerationStartError,
                    >,
                > + Send
                + '_,
        >,
    > {
        self.received_decisions_commands
            .lock()
            .expect("the stub decisions command log lock should not be poisoned")
            .push(decisions_command);
        let decisions_output = self.decisions_output.clone();
        Box::pin(async move {
            let Some(decisions_output) = decisions_output else {
                return Err(GenerationStartError::WorkerUnavailable);
            };
            let (decisions_result_sender, decisions_result_receiver) = mpsc::channel(1);
            tokio::spawn(async move {
                let _ = decisions_result_sender.send(decisions_output).await;
            });
            Ok(decisions_result_receiver)
        })
    }

    fn start_speech_generation(
        &self,
        speech_command: SpeechCommand,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = Result<
                        mpsc::Receiver<Result<SpeechOutput, SpeechExecutionError>>,
                        GenerationStartError,
                    >,
                > + Send
                + '_,
        >,
    > {
        self.received_speech_commands
            .lock()
            .expect("the stub speech command log lock should not be poisoned")
            .push(speech_command);
        let speech_output = self.speech_output.clone();
        Box::pin(async move {
            let Some(speech_output) = speech_output else {
                return Err(GenerationStartError::WorkerUnavailable);
            };
            let (speech_result_sender, speech_result_receiver) = mpsc::channel(1);
            tokio::spawn(async move {
                let _ = speech_result_sender.send(speech_output).await;
            });
            Ok(speech_result_receiver)
        })
    }
}

pub(crate) fn ready_stub_executor(ready_model_id: &str) -> Arc<StubGenerationExecutor> {
    let model_capabilities = ChatModelCapabilities {
        supports_reasoning: true,
        supports_tool_calls: false,
        has_vision: false,
        max_input_tokens: 1_024,
        max_output_tokens: 128,
        context_window: 2_048,
        reasoning_efforts: Vec::new(),
        default_reasoning_effort: None,
    };
    Arc::new(StubGenerationExecutor {
        stream_events: vec![
            ChatGenerationStreamEvent::TextFragment("Hello".to_owned()),
            ChatGenerationStreamEvent::TextFragment(" world".to_owned()),
            ChatGenerationStreamEvent::Completed {
                prompt_token_count: 5,
                generated_token_count: 2,
                reasoning_token_count: 0,
                astro_ssd_prompt_cache_restored_token_count: 0,
                reason: ChatGenerationCompletionReason::EndOfSequence,
            },
        ],
        ..StubGenerationExecutor::with_health_snapshot(WorkerHealthSnapshot::ready_with_model(
            ready_model_id.to_owned(),
            model_capabilities,
        ))
    })
}

/// A ready stub whose worker serves image requests with the given outcome.
pub(crate) fn ready_stub_executor_with_image(
    ready_model_id: &str,
    image_output: Result<ImageGenerationOutput, ImageGenerationExecutionError>,
) -> Arc<StubGenerationExecutor> {
    let mut stub_executor = ready_stub_executor(ready_model_id);
    Arc::get_mut(&mut stub_executor)
        .expect("the stub executor should be uniquely owned here")
        .image_output = Some(image_output);
    stub_executor
}

/// A discovered text-to-image model whose envelope is the FLUX family's
/// (64 to 1,024 pixels, multiples of 16, four steps), so size rejections are
/// exercised against real numbers.
pub(crate) fn ipc_image_discovered_model(model_id: &str) -> DiscoveredModel {
    DiscoveredModel {
        model_id: model_id.to_owned(),
        provider_model_id: None,
        model_family: config::FLUX2_KLEIN_MODEL_FAMILY,
        revision: "ipc-image-test-revision".to_owned(),
        model_directory: PathBuf::from(format!("/tmp/models/{model_id}")),
        capabilities: ModelCapabilities::ImageGeneration(ImageGenerationCapabilities {
            supports_text_to_image: true,
            supports_image_editing: false,
            supports_multiple_reference_images: false,
            default_steps: 4,
            minimum_dimension_pixels: 64,
            maximum_dimension_pixels: 1_024,
            dimension_multiple_pixels: 16,
        }),
        license: None,
        model_size_bytes: 2_000_000_000,
    }
}

/// A ready stub whose worker serves decision requests with the given outcome.
pub(crate) fn ready_stub_executor_with_decisions(
    ready_model_id: &str,
    decisions_output: Result<DecisionsOutput, DecisionsExecutionError>,
) -> Arc<StubGenerationExecutor> {
    let mut stub_executor = ready_stub_executor(ready_model_id);
    Arc::get_mut(&mut stub_executor)
        .expect("the stub executor should be uniquely owned here")
        .decisions_output = Some(decisions_output);
    stub_executor
}

pub(crate) fn ready_stub_executor_with_speech(
    ready_model_id: &str,
    speech_output: Result<SpeechOutput, SpeechExecutionError>,
) -> Arc<StubGenerationExecutor> {
    let mut stub_executor = ready_stub_executor(ready_model_id);
    Arc::get_mut(&mut stub_executor)
        .expect("the stub executor should be uniquely owned here")
        .speech_output = Some(speech_output);
    stub_executor
}

/// A discovered Kokoro model offering one voice.
pub(crate) fn ipc_speech_discovered_model(model_id: &str) -> DiscoveredModel {
    DiscoveredModel {
        model_id: model_id.to_owned(),
        provider_model_id: None,
        model_family: config::KOKORO_MODEL_FAMILY,
        revision: "ipc-speech-test-revision".to_owned(),
        model_directory: PathBuf::from(format!("/tmp/models/{model_id}")),
        capabilities: ModelCapabilities::Speech(config::SpeechModelCapabilities {
            model_family: config::KOKORO_MODEL_FAMILY,
            sample_rate_hertz: 24_000,
            voice_names: vec!["af_heart".to_owned()],
            default_voice_name: "af_heart".to_owned(),
            supports_speed: true,
        }),
        license: None,
        model_size_bytes: 330_000_000,
    }
}

/// A discovered decision model with the English Laya checkpoint's limit.
pub(crate) fn ipc_decision_discovered_model(model_id: &str) -> DiscoveredModel {
    DiscoveredModel {
        model_id: model_id.to_owned(),
        provider_model_id: None,
        model_family: config::LAYA_MODEL_FAMILY,
        revision: "ipc-decision-test-revision".to_owned(),
        model_directory: PathBuf::from(format!("/tmp/models/{model_id}")),
        capabilities: ModelCapabilities::Decisions(config::DecisionModelCapabilities {
            maximum_tokens_per_question: 512,
        }),
        license: None,
        model_size_bytes: 500_000_000,
    }
}

pub(crate) fn ready_stub_executor_with_embeddings(
    ready_model_id: &str,
    embeddings_output: Result<EmbeddingsOutput, EmbeddingsExecutionError>,
) -> Arc<StubGenerationExecutor> {
    let mut stub_executor = ready_stub_executor(ready_model_id);
    Arc::get_mut(&mut stub_executor)
        .expect("the stub executor should be uniquely owned here")
        .embeddings_output = Some(embeddings_output);
    stub_executor
}

pub(crate) async fn start_stub_daemon_ipc_service(
    state_directory: &Path,
    stub_executor: Arc<StubGenerationExecutor>,
) -> DaemonIpcService {
    start_stub_daemon_ipc_service_with_runtime_config(state_directory, stub_executor, None).await
}

pub(crate) async fn start_stub_daemon_ipc_service_with_runtime_config(
    state_directory: &Path,
    stub_executor: Arc<StubGenerationExecutor>,
    reloadable_config: Option<Arc<RwLock<ResolvedRuntimeConfig>>>,
) -> DaemonIpcService {
    let instance_paths = AstronomicalInstancePaths::for_state_directory(
        state_directory.to_path_buf(),
        AstronomicalRuntimeInstance::Development,
    );
    let daemon_attribution_log = disabled_daemon_attribution_log(state_directory);
    let generation_context = DaemonIpcGenerationContext {
        executor: Arc::clone(&stub_executor) as Arc<dyn WorkerRequestExecutor>,
        reloadable_config,
        next_chat_request_id: Arc::new(AtomicU64::new(1)),
        download_catalog: bundled_test_download_catalog(),
        library_download_coordinator: None,
        instance_paths: instance_paths.clone(),
        worker_control: None,
        client_activity_monitor: None,
    };
    timeout(
        HANDSHAKE_TEST_TIMEOUT,
        start_daemon_ipc_service(&instance_paths, generation_context, &daemon_attribution_log),
    )
    .await
    .expect("the daemon IPC service start should finish inside the test timeout")
    .expect("the daemon IPC service should start on the instance socket")
}

pub(crate) fn text_only_chat_generate_request(model: &str) -> DaemonRequest {
    DaemonRequest::ChatGenerate {
        model: model.to_owned(),
        messages: vec![ChatMessage::User {
            content: "Say hello".to_owned(),
            images: vec![],
        }],
        settings: ChatGenerationSettings::with_max_output_tokens(128),
        schema_json: None,
    }
}
