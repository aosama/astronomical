#![deny(unsafe_code)]
//! The local inference daemon composition root: framed Unix-socket IPC service,
//! single-instance locking, startup failure persistence, and re-exports of the
//! focused `daemon-observatory`, `daemon-supervisor`, and `daemon-http` crates.

mod instance_lock;
mod ipc;
mod startup_failure;

pub use daemon_http::{
    ASTRONOMICAL_SKILL_NAME, ActiveRequestProgress, ApplicationBuildIdentity,
    AstroSsdPromptCacheClearOutcome, AstroSsdPromptCacheSummary, AvailableModelUpdate,
    ChatGenerationExecutor, ChatGenerationStreamErrorCode, ChatGenerationStreamEvent,
    ClientActivityMonitor, CompletedRequestWork, CompletedToolCall, CompletionArgumentsRecord,
    CompletionAttributionLog, CompletionAttributionRecord, CompletionToolCallRecord,
    ConfigReloadDecision, ConfigReloadDiff, DaemonPerformanceAttributionLog,
    DaemonPerformanceMeasurement, DaemonPerformanceOperation, DecisionsExecutionError,
    DecisionsOutput, DiskCapacityQuery, DownloadCatalog, DownloadCatalogEntry,
    DownloadCatalogError, DownloadCatalogFamily, DownloadCatalogRole, DownloadDiskCapacityCheck,
    DownloadDiskPreflight, DownloadDiskPreflightError, DownloadFileDigest, DownloadJob,
    DownloadJobError, DownloadJobFile, DownloadJobPublicErrorCode, DownloadJobState,
    DownloadJobStore, DownloadJobStoreError, DownloadManifestPreflight,
    DownloadManifestPreflightError, DownloadPayloadTransfer, DownloadPayloadTransferError,
    DownloadPayloadTransferOutcome, DownloadProgressSnapshot, DownloadPublication,
    DownloadPublicationError, DownloadPublicationRefresh, DownloadTransferControl,
    EMBEDDED_SKILL_FILES, EmbeddingsExecutionError, EmbeddingsOutput, ExpertResidencySnapshot,
    Fs4DiskCapacityQuery, GenerationPerformanceLog, GenerationPerformanceRecord,
    GenerationQueueDepth, GenerationStartError, HubHttpMethod, HubHttpRequest, HubHttpResponse,
    HubHttpResponseError, HubLatestModelRevision, HubManifestFile, HubPayloadByteStream,
    HubPayloadFuture, HubPayloadRequest, HubPayloadResponse, HubPayloadTransport, HubTransport,
    HubTransportError, HubTransportFuture, HuggingFaceHub, HuggingFaceHubError,
    HuggingFaceHubLimits, HuggingFaceManifest, ImageGenerationExecutionError,
    ImageGenerationOutput, ImageGenerationPerformanceRecord, ImageGenerationTimeouts,
    LibraryDownloadCoordinator, LibraryDownloadCoordinatorError, LibraryModelDiscoveryRefresh,
    MAXIMUM_CONCURRENT_PAYLOAD_TRANSFERS, MacTrashCommand, MlxMemoryLimitUpdateOutcome,
    ModelFolderTrash, ModelFolderTrashError, ModelFolderWatch, ModelLibraryChange,
    ModelUnloadOutcome, ModelUpdateCheckSummary, ModelUpdateCheckTarget, ModelUpdateSource,
    ModelUpdateStore, OpenAiChatRequestDiagnosticSnapshot, OpenAiChatRequestInfoDiagnosticSnapshot,
    OpenAiChatTranslationError, OpenAiResponsesAssemblyError, OpenAiResponsesCollector,
    OpenAiResponsesStreamEncoder, OpenAiResponsesStreamEncodingError,
    OpenAiResponsesTranslationError, PAYLOAD_TRANSFER_SEGMENT_BYTES,
    PendingAstroSsdPromptCacheClear, PreparationResidencyCounts,
    ProductionLibraryApplicationServices, ReqwestHubTransport, ReqwestHubTransportBuildError,
    ResolvedConfigurationGeneration, ResolvedRuntimeConfig, ResolvedRuntimeConfigError,
    ResolvedRuntimeConfigResolver, RuntimeModelGenerationDefaults, RuntimeModelPolicy,
    SKILL_SITE_BASE_URL, ServingSessionSnapshot, ShutdownController, SkillInstallOutcome,
    SkillSettings, SkillUpdateError, SkillUpdateOutcome, SpeechExecutionError, SpeechOutput,
    SpeechTimeouts, StatusModelUpdateSummary, THIN_TALK_CANVAS_ORIGIN, TranscriptionExecutionError,
    TranscriptionOutput, VerifiedRemoteRevision, WorkerActivity, WorkerControlError, WorkerHandle,
    WorkerHealthSnapshot, WorkerHealthStatus, WorkerProcess, WorkerRequestExecutor,
    WorkerTerminationOutcome, application, application_build_identity, astronomical_skill,
    astronomical_skill_update, build_application, build_application_with_discovered_models,
    build_application_with_download_catalog, build_application_with_full_control,
    build_application_with_full_control_and_download_catalog,
    build_application_with_full_control_and_library_download,
    build_application_with_library_download, build_application_with_library_download_and_trash,
    build_application_with_shutdown, build_development_application_with_reload,
    build_openai_chat_request_diagnostic_snapshot,
    build_openai_chat_request_info_diagnostic_snapshot, bundled_skill_version,
    check_installed_catalog_models_for_updates, client_activity, config, downloaded_skill_version,
    generation_start_rejection_reason, install_astronomical_skill, keep_model_updates_checked,
    keep_skill_current, library, parse_linux_memory_pressure_level,
    parse_macos_memory_pressure_level, performance, problem_report_routes, problem_reports,
    production_skill_site_http_client, record_downloaded_skill_version, rest, serving,
    shutdown_control, skill_index_path, spawn_model_folder_watch, system_telemetry,
    translate_openai_chat_completion_request, translate_openai_responses_request,
    update_skill_from_site, worker,
};

pub use instance_lock::{AstronomicalInstanceLock, AstronomicalInstanceLockError};
pub use ipc::chat_schema as daemon_ipc_chat_schema;
pub use ipc::service::{DaemonIpcGenerationContext, DaemonIpcService, start_daemon_ipc_service};
pub use startup_failure::{
    StartupFailureStage, read_instance_lock_holder, read_last_startup_failure,
    record_startup_failure,
};
