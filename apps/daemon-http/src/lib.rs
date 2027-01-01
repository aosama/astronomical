#![deny(unsafe_code)]
//! Loopback OpenAI/Anthropic/control HTTP endpoints, application router,
//! model-library download & update services, and client activity middleware.

pub mod application;
pub mod application_build_identity;
pub mod astronomical_skill_update;
pub mod client_activity;
pub mod config;
pub mod library;
pub mod problem_report_routes;
pub mod rest;
pub mod shutdown_control;

pub use daemon_supervisor::{
    ASTRONOMICAL_SKILL_NAME, ActiveRequestProgress, AstroSsdPromptCacheClearOutcome,
    AstroSsdPromptCacheSummary, ChatGenerationExecutor, ChatGenerationStreamErrorCode,
    ChatGenerationStreamEvent, CompletedRequestWork, CompletedToolCall, CompletionArgumentsRecord,
    CompletionAttributionLog, CompletionAttributionRecord, CompletionToolCallRecord,
    ConfigReloadDecision, ConfigReloadDiff, DaemonPerformanceAttributionLog,
    DaemonPerformanceMeasurement, DaemonPerformanceOperation, DecisionsExecutionError,
    DecisionsOutput, EMBEDDED_SKILL_FILES, EmbeddingsExecutionError, EmbeddingsOutput,
    ExpertResidencySnapshot, GenerationPerformanceLog, GenerationPerformanceRecord,
    GenerationQueueDepth, GenerationStartError, ImageGenerationExecutionError,
    ImageGenerationOutput, ImageGenerationPerformanceRecord, ImageGenerationTimeouts,
    MlxMemoryLimitUpdateOutcome, ModelUnloadOutcome, PendingAstroSsdPromptCacheClear,
    PreparationResidencyCounts, ResolvedConfigurationGeneration, ResolvedRuntimeConfig,
    ResolvedRuntimeConfigError, ResolvedRuntimeConfigResolver, RuntimeModelGenerationDefaults,
    RuntimeModelPolicy, ServingSessionSnapshot, SkillInstallOutcome, SkillSettings,
    SpeechExecutionError, SpeechOutput, SpeechTimeouts, THIN_TALK_CANVAS_ORIGIN,
    TranscriptionExecutionError, TranscriptionOutput, WorkerActivity, WorkerControlError,
    WorkerHandle, WorkerHealthSnapshot, WorkerHealthStatus, WorkerProcess, WorkerRequestExecutor,
    WorkerTerminationOutcome, astronomical_skill, bundled_skill_version, downloaded_skill_version,
    generation_start_rejection_reason, install_astronomical_skill,
    parse_linux_memory_pressure_level, parse_macos_memory_pressure_level, performance,
    problem_reports, record_downloaded_skill_version, serving, skill_index_path, system_telemetry,
    worker,
};

pub use application::{
    build_application, build_application_with_discovered_models,
    build_application_with_download_catalog, build_application_with_full_control,
    build_application_with_full_control_and_download_catalog, build_application_with_shutdown,
    build_development_application_with_reload,
};
pub use application_build_identity::ApplicationBuildIdentity;
pub use astronomical_skill_update::{
    SKILL_SITE_BASE_URL, SkillUpdateError, SkillUpdateOutcome, keep_skill_current,
    production_skill_site_http_client, update_skill_from_site,
};
pub use client_activity::ClientActivityMonitor;
pub use library::application::{
    ProductionLibraryApplicationServices, build_application_with_full_control_and_library_download,
    build_application_with_library_download, build_application_with_library_download_and_trash,
};
pub use library::model_discovery_refresh::{LibraryModelDiscoveryRefresh, ModelLibraryChange};
pub use library::model_folder_trash::{MacTrashCommand, ModelFolderTrash, ModelFolderTrashError};
pub use library::model_folder_watch::{ModelFolderWatch, spawn_model_folder_watch};
pub use library::model_updates::{
    AvailableModelUpdate, ModelUpdateCheckSummary, ModelUpdateCheckTarget, ModelUpdateSource,
    ModelUpdateStore, StatusModelUpdateSummary, VerifiedRemoteRevision,
    check_installed_catalog_models_for_updates, keep_model_updates_checked,
};
pub use library::{
    DiskCapacityQuery, DownloadCatalog, DownloadCatalogEntry, DownloadCatalogError,
    DownloadCatalogFamily, DownloadCatalogRole, DownloadDiskCapacityCheck, DownloadDiskPreflight,
    DownloadDiskPreflightError, DownloadFileDigest, DownloadJob, DownloadJobError, DownloadJobFile,
    DownloadJobPublicErrorCode, DownloadJobState, DownloadJobStore, DownloadJobStoreError,
    DownloadManifestPreflight, DownloadManifestPreflightError, DownloadPayloadTransfer,
    DownloadPayloadTransferError, DownloadPayloadTransferOutcome, DownloadProgressSnapshot,
    DownloadPublication, DownloadPublicationError, DownloadPublicationRefresh,
    DownloadTransferControl, Fs4DiskCapacityQuery, HubHttpMethod, HubHttpRequest, HubHttpResponse,
    HubHttpResponseError, HubLatestModelRevision, HubManifestFile, HubPayloadByteStream,
    HubPayloadFuture, HubPayloadRequest, HubPayloadResponse, HubPayloadTransport, HubTransport,
    HubTransportError, HubTransportFuture, HuggingFaceHub, HuggingFaceHubError,
    HuggingFaceHubLimits, HuggingFaceManifest, LibraryDownloadCoordinator,
    LibraryDownloadCoordinatorError, MAXIMUM_CONCURRENT_PAYLOAD_TRANSFERS,
    PAYLOAD_TRANSFER_SEGMENT_BYTES, ReqwestHubTransport, ReqwestHubTransportBuildError,
};
pub use rest::chat_diagnostics::{
    OpenAiChatRequestDiagnosticSnapshot, OpenAiChatRequestInfoDiagnosticSnapshot,
    build_openai_chat_request_diagnostic_snapshot,
    build_openai_chat_request_info_diagnostic_snapshot,
};
pub use rest::openai::chat_translation::{
    OpenAiChatTranslationError, translate_openai_chat_completion_request,
};
pub use rest::openai::responses_assembly::{
    OpenAiResponsesAssemblyError, OpenAiResponsesCollector,
};
pub use rest::openai::responses_stream::{
    OpenAiResponsesStreamEncoder, OpenAiResponsesStreamEncodingError,
};
pub use rest::openai::responses_translation::{
    OpenAiResponsesTranslationError, translate_openai_responses_request,
};
pub use shutdown_control::ShutdownController;
