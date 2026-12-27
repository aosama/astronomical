#![forbid(unsafe_code)]

use std::{
    env, io,
    net::SocketAddr,
    path::PathBuf,
    process::ExitCode,
    sync::{Arc, RwLock, atomic::AtomicU64},
    time::Duration,
};

use astronomical_daemon::{
    ApplicationBuildIdentity, AstronomicalInstanceLock, CompletionAttributionLog,
    DaemonIpcGenerationContext, DaemonPerformanceAttributionLog, DaemonPerformanceMeasurement,
    DaemonPerformanceOperation, DownloadCatalog, DownloadCatalogError, GenerationPerformanceLog,
    ImageGenerationTimeouts, LibraryDownloadCoordinator, LibraryDownloadCoordinatorError,
    LibraryModelDiscoveryRefresh, ProductionLibraryApplicationServices,
    ReqwestHubTransportBuildError, ResolvedRuntimeConfig, ResolvedRuntimeConfigError,
    ResolvedRuntimeConfigResolver, ShutdownController, StartupFailureStage, WorkerControlError,
    WorkerHandle, build_application_with_full_control_and_library_download,
    read_instance_lock_holder, record_startup_failure, start_daemon_ipc_service,
};
use config::{
    AstronomicalConfig, AstronomicalConfigError, AstronomicalInstancePaths, LoggingConfig,
};
use ipc_protocol::DaemonTransportError;
use thiserror::Error;
use tokio::net::TcpListener;
use tracing_subscriber::{EnvFilter, fmt};

#[cfg(target_os = "macos")]
const WORKER_MODEL_LOAD_TIMEOUT: Duration = Duration::from_secs(60);
/// A load runs one prompt chunk to measure the engine's MLX working buffers.
/// On MLX's CPU backend that chunk alone can take most of a minute for the
/// smallest chat model, so the Metal build's minute would contain healthy
/// loads there.
#[cfg(not(target_os = "macos"))]
const WORKER_MODEL_LOAD_TIMEOUT: Duration = Duration::from_secs(600);

mod daemon_arguments;
mod shutdown_sequence;
mod stop_signals;
use daemon_arguments::{DaemonArguments, DaemonCommand};
use shutdown_sequence::serve_until_shutdown;
use stop_signals::StopSignals;

#[tokio::main]
async fn main() -> ExitCode {
    let daemon_command = match DaemonArguments::parse(std::env::args_os()) {
        Ok(daemon_command) => daemon_command,
        Err(argument_error) => {
            eprintln!(
                "astronomicald: {argument_error}\n\n{}",
                daemon_arguments::help_text()
            );
            return ExitCode::from(2);
        }
    };
    let daemon_arguments = match daemon_command {
        DaemonCommand::Help => {
            print!("{}", daemon_arguments::help_text());
            return ExitCode::SUCCESS;
        }
        DaemonCommand::Version => {
            println!(
                "{}",
                ApplicationBuildIdentity::current().command_line_version()
            );
            return ExitCode::SUCCESS;
        }
        DaemonCommand::Run(daemon_arguments) => daemon_arguments,
    };
    let instance_paths = match daemon_arguments.resolve_instance_paths() {
        Ok(instance_paths) => instance_paths,
        Err(configuration_error) => {
            eprintln!("astronomicald configuration failed: {configuration_error}");
            return ExitCode::FAILURE;
        }
    };
    let _instance_lock =
        match AstronomicalInstanceLock::acquire(&instance_paths.instance_lock_file_path()) {
            Ok(instance_lock) => instance_lock,
            Err(lock_error) => {
                // The menu spawns this process with stderr discarded, so the
                // lock conflict must survive on disk for the UI to explain it.
                record_startup_failure(
                    instance_paths.state_directory(),
                    StartupFailureStage::InstanceLock,
                    &lock_error,
                    read_instance_lock_holder(instance_paths.state_directory()),
                );
                eprintln!("astronomicald startup failed: {lock_error}");
                return ExitCode::FAILURE;
            }
        };
    let user_config = match AstronomicalConfig::load_from_instance_paths(instance_paths.clone()) {
        Ok(user_config) => user_config,
        Err(configuration_error) => {
            record_startup_failure(
                instance_paths.state_directory(),
                StartupFailureStage::Configuration,
                &configuration_error,
                None,
            );
            eprintln!("astronomicald configuration failed: {configuration_error}");
            return ExitCode::FAILURE;
        }
    };
    let _logging_guard = match initialize_tracing(&user_config) {
        Ok(logging_guard) => logging_guard,
        Err(initialization_error) => {
            record_startup_failure(
                instance_paths.state_directory(),
                StartupFailureStage::LoggingInitialization,
                &initialization_error,
                None,
            );
            eprintln!("astronomicald logging initialization failed: {initialization_error}");
            return ExitCode::FAILURE;
        }
    };
    refresh_astronomical_skill(&instance_paths);
    match run_daemon(instance_paths, user_config).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(daemon_error) => {
            eprintln!("astronomicald failed: {daemon_error}");
            ExitCode::FAILURE
        }
    }
}

/// Brings the skill agents read up to date with this release. A Mac whose
/// state folder refuses the write still serves models, so a failure is logged
/// and startup goes on.
fn refresh_astronomical_skill(instance_paths: &AstronomicalInstancePaths) {
    match astronomical_daemon::install_astronomical_skill(&instance_paths.skill_directory()) {
        Ok(install_outcome) => tracing::info!(
            files_written = install_outcome.files_written,
            stale_files_removed = install_outcome.stale_files_removed,
            "Astronomical skill is up to date"
        ),
        Err(install_error) => tracing::warn!(
            error = %install_error,
            "the Astronomical skill could not be written"
        ),
    }
}

fn initialize_tracing(
    user_config: &AstronomicalConfig,
) -> Result<tracing_appender::non_blocking::WorkerGuard, DaemonError> {
    let logging_config = user_config.logging()?;
    std::fs::create_dir_all(logging_config.directory()).map_err(DaemonError::CreateLogDirectory)?;
    let file_appender = tracing_appender::rolling::Builder::new()
        .rotation(tracing_appender::rolling::Rotation::HOURLY)
        .filename_prefix("daemon")
        .filename_suffix("log")
        .max_log_files(logging_config.retained_files())
        .build(logging_config.directory())
        .map_err(DaemonError::CreateLogAppender)?;
    // The local API must remain responsive when its diagnostic disk is slow.
    // Keep a small lossy queue instead of tracing-appender's much larger default.
    let (file_writer, guard) = tracing_appender::non_blocking::NonBlockingBuilder::default()
        .buffered_lines_limit(logging_config.buffered_line_limit())
        .lossy(true)
        .thread_name("astronomical-daemon-log-writer")
        .finish(file_appender);
    let filter = EnvFilter::new(logging_config.level().as_str());
    fmt()
        .with_env_filter(filter)
        .with_ansi(false)
        .with_thread_ids(true)
        .with_thread_names(true)
        .with_target(true)
        .with_writer(file_writer)
        .try_init()
        .map_err(|source| DaemonError::InitializeTracing {
            reason: source.to_string(),
        })?;
    Ok(guard)
}

/// Logging policy and the daemon performance-attribution log every phase writes through.
struct DaemonLogContext {
    logging_config: LoggingConfig,
    daemon_attribution_log: DaemonPerformanceAttributionLog,
}

/// Resolver, resolved runtime snapshot, and the bound REST listener produced at startup.
struct BoundDaemonRuntime {
    runtime_config_resolver: ResolvedRuntimeConfigResolver,
    resolved_runtime_config: ResolvedRuntimeConfig,
    listener: TcpListener,
    bound_daemon_address: SocketAddr,
}

/// Owned singletons that the REST and IPC surfaces must share, wired once at startup.
struct DaemonServices {
    reloadable_config: Arc<RwLock<ResolvedRuntimeConfig>>,
    next_chat_request_id: Arc<AtomicU64>,
    shutdown_controller: ShutdownController,
    internal_shutdown_receiver: tokio::sync::watch::Receiver<bool>,
    download_catalog: Arc<DownloadCatalog>,
    library_download_coordinator: Arc<LibraryDownloadCoordinator>,
    neural_engine_prewarm_wakeup: Arc<tokio::sync::Notify>,
    model_update_store: astronomical_daemon::ModelUpdateStore,
    model_update_hub: astronomical_daemon::HuggingFaceHub,
}

/// Inputs for building the shared daemon services; owned fields are consumed.
struct DaemonServiceAssembly<'a> {
    instance_paths: &'a AstronomicalInstancePaths,
    user_config: &'a AstronomicalConfig,
    worker_handle: &'a WorkerHandle,
    runtime_config_resolver: &'a ResolvedRuntimeConfigResolver,
    resolved_runtime_config: ResolvedRuntimeConfig,
    download_catalog: DownloadCatalog,
    daemon_attribution_log: &'a DaemonPerformanceAttributionLog,
}

struct DaemonSurfaceStartup {
    instance_paths: AstronomicalInstancePaths,
    worker_handle: WorkerHandle,
    runtime_config_resolver: ResolvedRuntimeConfigResolver,
    services: DaemonServices,
}

async fn run_daemon(
    instance_paths: AstronomicalInstancePaths,
    user_config: AstronomicalConfig,
) -> Result<(), DaemonError> {
    let DaemonLogContext {
        logging_config,
        daemon_attribution_log,
    } = open_daemon_log_context(&user_config)?;
    let download_catalog = load_bundled_download_catalog(&daemon_attribution_log)?;
    let BoundDaemonRuntime {
        runtime_config_resolver,
        resolved_runtime_config,
        listener,
        bound_daemon_address,
    } = bind_daemon_listener(&instance_paths, &user_config).await?;
    let worker_handle =
        launch_daemon_worker(&resolved_runtime_config, &logging_config, &user_config).await?;
    let services = assemble_daemon_services(DaemonServiceAssembly {
        instance_paths: &instance_paths,
        user_config: &user_config,
        worker_handle: &worker_handle,
        runtime_config_resolver: &runtime_config_resolver,
        resolved_runtime_config,
        download_catalog,
        daemon_attribution_log: &daemon_attribution_log,
    })
    .await?;

    let (application, daemon_ipc_service, internal_shutdown_receiver) = start_daemon_surfaces(
        DaemonSurfaceStartup {
            instance_paths,
            worker_handle: worker_handle.clone(),
            runtime_config_resolver,
            services,
        },
        &daemon_attribution_log,
    )
    .await?;

    // Listening starts before the address is printed, so a stop sent the
    // moment that line appears is still an orderly exit.
    let stop_signals = StopSignals::listen(internal_shutdown_receiver);
    println!("astronomicald listening on http://{bound_daemon_address}");

    serve_until_shutdown(
        listener,
        application,
        stop_signals,
        worker_handle,
        daemon_ipc_service,
    )
    .await
}

async fn start_daemon_surfaces(
    startup: DaemonSurfaceStartup,
    daemon_attribution_log: &DaemonPerformanceAttributionLog,
) -> Result<
    (
        axum::Router,
        astronomical_daemon::DaemonIpcService,
        tokio::sync::watch::Receiver<bool>,
    ),
    DaemonError,
> {
    let DaemonSurfaceStartup {
        instance_paths,
        worker_handle,
        runtime_config_resolver,
        services:
            DaemonServices {
                reloadable_config,
                next_chat_request_id,
                shutdown_controller,
                internal_shutdown_receiver,
                download_catalog,
                library_download_coordinator,
                neural_engine_prewarm_wakeup,
                model_update_store,
                model_update_hub,
            },
    } = startup;

    // The daemon IPC service must start before the builder consumes the
    // worker handle: the CLI socket shares the worker, client monitor, and
    // request-id counter with the REST surface, so all three must exist first.
    let client_activity_monitor = Arc::new(astronomical_daemon::ClientActivityMonitor::new());
    let daemon_ipc_service = start_daemon_ipc_service(
        &instance_paths,
        DaemonIpcGenerationContext {
            executor: Arc::new(worker_handle.clone()),
            reloadable_config: Some(Arc::clone(&reloadable_config)),
            next_chat_request_id: Arc::clone(&next_chat_request_id),
            download_catalog: Arc::clone(&download_catalog),
            library_download_coordinator: Some(Arc::clone(&library_download_coordinator)),
            instance_paths: instance_paths.clone(),
            worker_control: Some(worker_handle.clone()),
            client_activity_monitor: Some(Arc::clone(&client_activity_monitor)),
        },
        daemon_attribution_log,
    )
    .await
    .map_err(DaemonError::StartDaemonIpc)?;
    let prewarm_shutdown_receiver = shutdown_controller.subscribe();
    let model_updates_shutdown_receiver = shutdown_controller.subscribe();
    let managed_models_directory = library_download_coordinator
        .models_directory()
        .to_path_buf();
    let model_update_discovery_refresh = library_download_coordinator.discovery_refresh();
    let neural_engine_prewarm_in_flight = Arc::new(RwLock::new(None));
    let application = build_application_with_full_control_and_library_download(
        ProductionLibraryApplicationServices {
            worker_handle: worker_handle.clone(),
            next_chat_request_id,
            reloadable_config: Arc::clone(&reloadable_config),
            runtime_config_resolver,
            shutdown_controller,
            download_catalog: Arc::clone(&download_catalog),
            library_download_coordinator,
            neural_engine_prewarm_wakeup: Arc::clone(&neural_engine_prewarm_wakeup),
            neural_engine_prewarm_in_flight: Arc::clone(&neural_engine_prewarm_in_flight),
            model_update_store: model_update_store.clone(),
            model_update_hub: model_update_hub.clone(),
            client_activity_monitor,
        },
    );

    spawn_background_upkeep_tasks(BackgroundUpkeepContext {
        reloadable_config: &reloadable_config,
        worker_handle: &worker_handle,
        instance_paths: &instance_paths,
        neural_engine_prewarm_wakeup,
        neural_engine_prewarm_in_flight,
        prewarm_shutdown_receiver,
        download_catalog,
        managed_models_directory,
        model_update_discovery_refresh,
        model_update_store,
        model_update_hub,
        model_updates_shutdown_receiver,
    });
    Ok((application, daemon_ipc_service, internal_shutdown_receiver))
}

struct BackgroundUpkeepContext<'a> {
    reloadable_config: &'a Arc<RwLock<ResolvedRuntimeConfig>>,
    worker_handle: &'a WorkerHandle,
    instance_paths: &'a AstronomicalInstancePaths,
    neural_engine_prewarm_wakeup: Arc<tokio::sync::Notify>,
    neural_engine_prewarm_in_flight: Arc<RwLock<Option<String>>>,
    prewarm_shutdown_receiver: tokio::sync::watch::Receiver<bool>,
    download_catalog: Arc<DownloadCatalog>,
    managed_models_directory: PathBuf,
    model_update_discovery_refresh: Arc<dyn astronomical_daemon::DownloadPublicationRefresh>,
    model_update_store: astronomical_daemon::ModelUpdateStore,
    model_update_hub: astronomical_daemon::HuggingFaceHub,
    model_updates_shutdown_receiver: tokio::sync::watch::Receiver<bool>,
}

/// Starts the work that runs beside serving and ends with the process.
fn spawn_background_upkeep_tasks(upkeep: BackgroundUpkeepContext<'_>) {
    // The look for a newer skill runs beside serving and ends with the process.
    tokio::spawn(astronomical_daemon::keep_skill_current(
        Arc::clone(upkeep.reloadable_config),
        upkeep.instance_paths.skill_directory(),
        ApplicationBuildIdentity::current().version,
    ));
    tokio::spawn(astronomical_daemon::keep_neural_engine_models_prewarmed(
        astronomical_daemon::NeuralEnginePrewarmTarget {
            reloadable_config: Arc::clone(upkeep.reloadable_config),
            worker_handle: upkeep.worker_handle.clone(),
            state_directory: upkeep.instance_paths.state_directory().to_path_buf(),
            wakeup_notify: upkeep.neural_engine_prewarm_wakeup,
            in_flight_model_id: upkeep.neural_engine_prewarm_in_flight,
            shutdown_receiver: upkeep.prewarm_shutdown_receiver,
        },
    ));
    tokio::spawn(astronomical_daemon::keep_model_updates_checked(
        astronomical_daemon::ModelUpdateCheckTarget {
            download_catalog: upkeep.download_catalog,
            reloadable_config: Arc::clone(upkeep.reloadable_config),
            managed_models_directory: Some(upkeep.managed_models_directory),
            discovery_refresh: Some(upkeep.model_update_discovery_refresh),
            hub: upkeep.model_update_hub,
            update_store: upkeep.model_update_store,
            wakeup_notify: Arc::new(tokio::sync::Notify::new()),
            shutdown_receiver: upkeep.model_updates_shutdown_receiver,
        },
    ));
}

fn open_daemon_log_context(
    user_config: &AstronomicalConfig,
) -> Result<DaemonLogContext, DaemonError> {
    let logging_config = user_config.logging()?;
    let daemon_attribution_log = DaemonPerformanceAttributionLog::open(
        logging_config.directory(),
        user_config.performance_attribution_enabled(),
    )
    .map_err(DaemonError::CreateDaemonPerformanceAttributionLog)?;
    Ok(DaemonLogContext {
        logging_config,
        daemon_attribution_log,
    })
}

fn load_bundled_download_catalog(
    daemon_attribution_log: &DaemonPerformanceAttributionLog,
) -> Result<DownloadCatalog, DaemonError> {
    daemon_attribution_log
        .measure_operation(
            DaemonPerformanceOperation::LibraryCatalogLoad,
            DownloadCatalog::load_bundled,
            |catalog_outcome| match catalog_outcome {
                Ok(download_catalog) => DaemonPerformanceMeasurement::successful_catalog_load(
                    download_catalog.entry_count(),
                ),
                Err(_) => DaemonPerformanceMeasurement::failure(),
            },
        )
        .map_err(DaemonError::RecordDaemonPerformanceAttribution)?
        .map_err(DaemonError::LoadDownloadCatalog)
}

async fn bind_daemon_listener(
    instance_paths: &AstronomicalInstancePaths,
    user_config: &AstronomicalConfig,
) -> Result<BoundDaemonRuntime, DaemonError> {
    let runtime_config_resolver = ResolvedRuntimeConfigResolver::for_instance(
        instance_paths.clone(),
        fallback_worker_executable_path()?,
    );
    let resolved_runtime_config = runtime_config_resolver
        .resolve(user_config)
        .map_err(DaemonError::ResolveRuntimeConfig)?;
    let daemon_bind_address = resolved_runtime_config
        .bind_address
        .parse::<SocketAddr>()
        .map_err(DaemonError::ParseResolvedBindAddress)?;
    let listener = TcpListener::bind(daemon_bind_address)
        .await
        .map_err(DaemonError::BindDaemon)?;
    let bound_daemon_address = listener
        .local_addr()
        .map_err(DaemonError::ReadBoundDaemonAddress)?;
    tracing::info!(
        bind_address = %bound_daemon_address,
        channel = instance_paths
            .runtime_instance()
            .map_or("explicit", config::AstronomicalRuntimeInstance::as_str),
        version = ApplicationBuildIdentity::current().version,
        commit = ApplicationBuildIdentity::current().commit,
        configuration_generation = %resolved_runtime_config.configuration_generation,
        "Astronomical REST API listener bound"
    );
    Ok(BoundDaemonRuntime {
        runtime_config_resolver,
        resolved_runtime_config,
        listener,
        bound_daemon_address,
    })
}

async fn launch_daemon_worker(
    resolved_runtime_config: &ResolvedRuntimeConfig,
    logging_config: &LoggingConfig,
    user_config: &AstronomicalConfig,
) -> Result<WorkerHandle, DaemonError> {
    let performance_log = GenerationPerformanceLog::open(logging_config.directory())
        .map_err(DaemonError::CreatePerformanceLog)?;
    let completion_log = CompletionAttributionLog::open(
        logging_config.directory(),
        user_config.completion_attribution_enabled(),
    )
    .map_err(DaemonError::CreateCompletionAttributionLog)?;
    match WorkerHandle::launch_with_startup_configuration_and_image_generation_timeouts(
        &resolved_runtime_config.worker_executable_path,
        WORKER_MODEL_LOAD_TIMEOUT,
        ImageGenerationTimeouts::DEFAULT,
        performance_log,
        completion_log,
        Arc::clone(&resolved_runtime_config.model_policy_catalog),
        resolved_runtime_config.worker_startup_configuration(),
    )
    .await
    {
        Ok(worker_handle) => {
            worker_handle
                .set_idle_model_unload_seconds(resolved_runtime_config.idle_model_unload_seconds);
            Ok(worker_handle)
        }
        Err(worker_start_error) => {
            // Stderr alone is lost once the menu-bar agent restarts the engine;
            // the daemon log keeps the worker's exit status and stderr tail.
            tracing::error!(%worker_start_error, "astronomicald worker unavailable");
            eprintln!("astronomicald worker unavailable: {worker_start_error}");
            Ok(WorkerHandle::unavailable())
        }
    }
}

async fn assemble_daemon_services(
    assembly: DaemonServiceAssembly<'_>,
) -> Result<DaemonServices, DaemonError> {
    let DaemonServiceAssembly {
        instance_paths,
        user_config,
        worker_handle,
        runtime_config_resolver,
        resolved_runtime_config,
        download_catalog,
        daemon_attribution_log,
    } = assembly;
    let reloadable_config = Arc::new(RwLock::new(resolved_runtime_config));
    let next_chat_request_id = Arc::new(AtomicU64::new(1));
    let shutdown_controller = ShutdownController::new();
    let internal_shutdown_receiver = shutdown_controller.subscribe();
    let download_catalog = Arc::new(download_catalog);
    let hub_transport = Arc::new(
        astronomical_daemon::ReqwestHubTransport::production()
            .map_err(DaemonError::BuildHubTransport)?,
    );
    let model_update_hub = astronomical_daemon::HuggingFaceHub::new(hub_transport.clone());
    let model_update_store =
        astronomical_daemon::ModelUpdateStore::in_state_directory(instance_paths.state_directory());
    let neural_engine_prewarm_wakeup = Arc::new(tokio::sync::Notify::new());
    let discovery_refresh = Arc::new(
        LibraryModelDiscoveryRefresh::new(
            runtime_config_resolver.clone(),
            Arc::clone(&reloadable_config),
            worker_handle.clone(),
        )
        .with_models_changed_notify(Arc::clone(&neural_engine_prewarm_wakeup)),
    );
    // The download coordinator is built once and is not rebuilt on config
    // reload, so the override only takes effect on the next application start.
    let models_download_directory = user_config
        .model_download_directory()
        .cloned()
        .unwrap_or_else(|| instance_paths.models_directory());
    let library_download_coordinator = Arc::new(
        astronomical_daemon::LibraryDownloadCoordinator::new(
            Arc::clone(&download_catalog),
            models_download_directory,
            Arc::new(astronomical_daemon::Fs4DiskCapacityQuery),
            hub_transport.clone(),
            hub_transport,
            Arc::clone(&discovery_refresh)
                as Arc<dyn astronomical_daemon::DownloadPublicationRefresh>,
            daemon_attribution_log.clone(),
        )
        .with_replacement_support(
            Arc::new(astronomical_daemon::MacTrashCommand::new()),
            Some(worker_handle.clone()),
            Some(model_update_store.clone()),
        ),
    );
    // Not joined at shutdown: it holds no state worth finishing, and the
    // shutdown signal ends its loop before the runtime stops.
    let _model_folder_watch_task = astronomical_daemon::spawn_model_folder_watch(
        astronomical_daemon::ModelFolderWatch {
            automatic_models_directory: instance_paths.models_directory(),
            reloadable_config: Arc::clone(&reloadable_config),
            discovery_refresh,
        },
        shutdown_controller.subscribe(),
    );
    library_download_coordinator
        .recover_startup_state()
        .await
        .map_err(DaemonError::RecoverLibraryDownload)?;
    // After recovery, so a list left from before the restart carries on only
    // once the recovered download's state is known.
    library_download_coordinator.start_queue_driver();
    Ok(DaemonServices {
        reloadable_config,
        next_chat_request_id,
        shutdown_controller,
        internal_shutdown_receiver,
        download_catalog,
        library_download_coordinator,
        neural_engine_prewarm_wakeup,
        model_update_store,
        model_update_hub,
    })
}

fn fallback_worker_executable_path() -> Result<PathBuf, DaemonError> {
    let daemon_executable_path =
        env::current_exe().map_err(DaemonError::ResolveCurrentExecutable)?;
    let executable_directory = daemon_executable_path
        .parent()
        .ok_or(DaemonError::MissingExecutableDirectory)?;
    let worker_executable_name = format!(
        "astronomical-inference-worker{}",
        std::env::consts::EXE_SUFFIX
    );
    let fallback_worker_executable_path = executable_directory.join(worker_executable_name);
    Ok(fallback_worker_executable_path)
}

#[derive(Debug, Error)]
enum DaemonError {
    #[error("invalid Astronomical configuration: {0}")]
    Configuration(#[from] AstronomicalConfigError),

    #[error("failed to bind daemon listener: {0}")]
    BindDaemon(#[source] io::Error),

    #[error("failed to resolve current daemon executable path: {0}")]
    ResolveCurrentExecutable(#[source] io::Error),

    #[error("current daemon executable path does not have a parent directory")]
    MissingExecutableDirectory,

    #[error("failed to read bound daemon listener address: {0}")]
    ReadBoundDaemonAddress(#[source] io::Error),

    #[error("failed to serve daemon HTTP listener: {0}")]
    ServeHttp(#[source] io::Error),

    #[error("failed to shut down inference worker: {0}")]
    ShutdownWorker(#[source] WorkerControlError),
    #[error("failed to start the daemon IPC service: {0}")]
    StartDaemonIpc(#[source] DaemonTransportError),
    #[error("failed to shut down the daemon IPC service: {0}")]
    ShutdownDaemonIpc(#[source] DaemonTransportError),
    #[error("failed to create the Astronomical log directory: {0}")]
    CreateLogDirectory(#[source] io::Error),
    #[error("failed to create the Astronomical log appender: {0}")]
    CreateLogAppender(#[source] tracing_appender::rolling::InitError),
    #[error("failed to create the performance log: {0}")]
    CreatePerformanceLog(#[source] io::Error),
    #[error("failed to create the completion attribution log: {0}")]
    CreateCompletionAttributionLog(#[source] io::Error),
    #[error("failed to create the daemon performance-attribution log: {0}")]
    CreateDaemonPerformanceAttributionLog(#[source] io::Error),
    #[error("failed to record daemon performance attribution: {0}")]
    RecordDaemonPerformanceAttribution(#[source] io::Error),
    #[error("invalid bundled download catalog: {0}")]
    LoadDownloadCatalog(#[source] DownloadCatalogError),
    #[error("failed to construct the Hugging Face transfer client: {0}")]
    BuildHubTransport(#[source] ReqwestHubTransportBuildError),
    #[error("failed to recover the durable Library download: {0}")]
    RecoverLibraryDownload(#[source] LibraryDownloadCoordinatorError),
    #[error("failed to resolve runtime configuration: {0}")]
    ResolveRuntimeConfig(#[source] ResolvedRuntimeConfigError),
    #[error("resolved daemon bind address became invalid: {0}")]
    ParseResolvedBindAddress(#[source] std::net::AddrParseError),
    #[error("failed to initialize Astronomical tracing: {reason}")]
    InitializeTracing { reason: String },
}
