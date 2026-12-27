use crate::config::config_reload::{ResolvedRuntimeConfig, ResolvedRuntimeConfigResolver};
use crate::library::{
    DownloadCatalog, LibraryDownloadCoordinator, library_catalog_routes, library_download_routes,
};
use crate::rest::status::status_check;
use crate::{
    WorkerHandle, WorkerRequestExecutor,
    console::console_assets::console_routes,
    rest::openai::chat_endpoint,
    rest::openai::models_endpoint::{list_models, retrieve_model},
    rest::openai::responses_endpoint,
    system_telemetry::system_telemetry_routes,
};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::{Method, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{delete, get, post, put},
};
use config::DiscoveredModel;
use rest_contract::MAX_REQUEST_BODY_BYTES;
use std::{
    path::PathBuf,
    sync::{
        Arc, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use tokio::sync::Mutex as AsyncMutex;
use tower_http::cors::{AllowOrigin, CorsLayer};

// The config file itself is capped at 1 MiB; this leaves room for the JSON around it.
const MAXIMUM_CONFIG_DOCUMENT_REQUEST_BYTES: usize = 2 * 1024 * 1024;

use crate::rest::request_body_budget::enforce_request_body_budget;
// Request counters restart with each Router. A process/time/instance namespace
// prevents an OpenCode conversation from confusing tool-call IDs after either
// a daemon restart or multiple in-process Router constructions in tests.
static NEXT_APPLICATION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub(crate) struct ApplicationState {
    pub(crate) completion_id_namespace: Arc<str>,
    pub(crate) next_chat_request_id: Arc<AtomicU64>,
    pub(crate) generation_executor: Arc<dyn WorkerRequestExecutor>,
    pub(crate) worker_control: Option<WorkerHandle>,
    /// Immutable release-bundled model catalog validated before production startup.
    pub(crate) download_catalog: Arc<DownloadCatalog>,
    pub(crate) library_download_coordinator: Option<Arc<LibraryDownloadCoordinator>>,
    /// Moves a removed model's folder to the Trash; tests substitute a fake.
    pub(crate) model_folder_trash: Arc<dyn crate::library::model_folder_trash::ModelFolderTrash>,
    /// Executable models discovered from configured directories at startup.
    pub(crate) discovered_models: Vec<DiscoveredModel>,
    /// Reloadable runtime config shared by the config-reload endpoint and the
    /// status/models endpoints. Present only when the application was built with
    /// Development reload support (`build_development_application_with_reload`).
    pub(crate) reloadable_config: Option<Arc<RwLock<ResolvedRuntimeConfig>>>,
    /// Most recently accepted persisted snapshot, which may intentionally lead
    /// the live serving snapshot while a restart is pending or failed.
    pub(crate) configured_config_snapshot: Option<Arc<RwLock<ResolvedRuntimeConfig>>>,
    /// Bounded public error retained while the durable document cannot be resolved.
    pub(crate) configuration_validation_error: Arc<RwLock<Option<String>>>,
    /// Startup-equivalent resolver used for each config reload.
    pub(crate) runtime_config_resolver: Option<ResolvedRuntimeConfigResolver>,
    /// Serializes request policy admission with configuration transitions and acknowledgements.
    pub(crate) configuration_transition_lock: Arc<AsyncMutex<()>>,
    /// Internal shutdown controller for `POST /v1/control/shutdown`.
    pub(crate) shutdown_controller: Option<crate::shutdown_control::ShutdownController>,
    /// Problem reports waiting for the person to read. Every application has
    /// one: it holds a few reports in memory and sends nothing.
    pub(crate) problem_report_desk: Arc<crate::problem_reports::ProblemReportDesk>,
    /// Optional wakeup signaled after a committed config reload so background
    /// Neural Engine pre-specialization picks up newly added or replaced bundles.
    pub(crate) neural_engine_prewarm_wakeup: Option<Arc<tokio::sync::Notify>>,
    /// Model ID currently undergoing background post-download or post-update
    /// Apple Neural Engine pre-specialization (`None` when idle).
    pub(crate) neural_engine_prewarm_in_flight: Arc<RwLock<Option<String>>>,
    /// Tracks verified Hugging Face model updates and temporary "Not now" reminder deferrals.
    pub(crate) model_update_store: crate::library::model_updates::ModelUpdateStore,
    /// Optional Hub client used by `POST /v1/library/updates/check` for on-demand
    /// Hugging Face revision checks.
    pub(crate) model_update_hub: Option<crate::library::HuggingFaceHub>,
    /// Live local client attribution, metadata-only recent history, and external-API pause switch.
    pub(crate) client_activity_monitor: Arc<crate::client_activity::ClientActivityMonitor>,
    /// Optional explicit models directory override for isolated N-gram REST tests.
    pub(crate) ngram_models_directory_override: Option<PathBuf>,
}

impl ApplicationState {
    /// Returns one consistent model-discovery snapshot for listing and routing.
    pub(crate) fn discovered_models_snapshot(&self) -> Vec<DiscoveredModel> {
        self.reloadable_config
            .as_ref()
            .and_then(|reloadable_config| {
                reloadable_config
                    .read()
                    .ok()
                    .map(|resolved_runtime_config| {
                        resolved_runtime_config.discovered_models.clone()
                    })
            })
            .unwrap_or_else(|| self.discovered_models.clone())
    }

    pub(crate) fn resolve_available_generation_model_id(
        &self,
        requested_model_id: &str,
        ready_model_id: Option<&str>,
    ) -> Option<String> {
        let discovered_models = self.discovered_models_snapshot();
        let known_model_ids: Vec<&str> = discovered_models
            .iter()
            .map(|discovered_model| discovered_model.model_id.as_str())
            .collect();
        let resolved_model_id = config::resolve_model_id(requested_model_id, &known_model_ids);
        let is_ready_model = ready_model_id == Some(resolved_model_id);
        let is_discovered_model = discovered_models
            .iter()
            .any(|discovered_model| discovered_model.model_id == resolved_model_id);
        (is_ready_model || is_discovered_model).then(|| resolved_model_id.to_owned())
    }
    pub(crate) fn base(generation_executor: Arc<dyn WorkerRequestExecutor>) -> Self {
        Self {
            completion_id_namespace: completion_id_namespace(),
            next_chat_request_id: Arc::new(AtomicU64::new(1)),
            generation_executor,
            worker_control: None,
            download_catalog: Arc::new(DownloadCatalog::empty()),
            library_download_coordinator: None,
            model_folder_trash: Arc::new(crate::library::model_folder_trash::MacTrashCommand::new()),
            discovered_models: Vec::new(),
            reloadable_config: None,
            configured_config_snapshot: None,
            configuration_validation_error: Arc::new(RwLock::new(None)),
            runtime_config_resolver: None,
            configuration_transition_lock: Arc::new(AsyncMutex::new(())),
            shutdown_controller: None,
            problem_report_desk: Arc::default(),
            neural_engine_prewarm_wakeup: None,
            neural_engine_prewarm_in_flight: Arc::new(RwLock::new(None)),
            model_update_store: crate::library::model_updates::ModelUpdateStore::in_memory(),
            model_update_hub: None,
            client_activity_monitor: Arc::new(crate::client_activity::ClientActivityMonitor::new()),
            ngram_models_directory_override: None,
        }
    }
}

/// Builds the bounded HTTP API using the supplied generation executor.
pub fn build_application(generation_executor: impl WorkerRequestExecutor) -> Router {
    build_application_with_discovered_models(generation_executor, Vec::new())
}

/// Builds the bounded HTTP API with a discovered-model listing.
pub fn build_application_with_discovered_models(
    generation_executor: impl WorkerRequestExecutor,
    discovered_models: Vec<DiscoveredModel>,
) -> Router {
    application_router(ApplicationState {
        discovered_models,
        ..ApplicationState::base(Arc::new(generation_executor))
    })
}

/// Builds the bounded HTTP API with an explicitly validated download catalog.
pub fn build_application_with_download_catalog(
    generation_executor: impl WorkerRequestExecutor,
    download_catalog: DownloadCatalog,
) -> Router {
    application_router(ApplicationState {
        download_catalog: Arc::new(download_catalog),
        ..ApplicationState::base(Arc::new(generation_executor))
    })
}

/// Builds the bounded HTTP API with an internal shutdown control endpoint.
/// The menu bar app calls `POST /v1/control/shutdown` to trigger a graceful
/// daemon exit without relying on OS signals.
pub fn build_application_with_shutdown(
    generation_executor: impl WorkerRequestExecutor,
    shutdown_controller: crate::shutdown_control::ShutdownController,
) -> Router {
    application_router(ApplicationState {
        shutdown_controller: Some(shutdown_controller),
        ..ApplicationState::base(Arc::new(generation_executor))
    })
}

/// Builds the bounded HTTP API with config-reload support. The supplied
/// `Arc<RwLock<ResolvedRuntimeConfig>>` is the live, reloadable runtime state.
/// The `development_home_directory` supplies isolated Development config reloads.
pub fn build_development_application_with_reload(
    generation_executor: impl WorkerRequestExecutor,
    reloadable_config: Arc<RwLock<ResolvedRuntimeConfig>>,
    development_home_directory: PathBuf,
) -> Router {
    let fallback_worker_executable_path = reloadable_config
        .read()
        .ok()
        .map(|resolved_config| resolved_config.worker_executable_path.clone())
        .unwrap_or_default();
    let runtime_config_resolver = ResolvedRuntimeConfigResolver::for_development_home_directory(
        development_home_directory,
        fallback_worker_executable_path,
    );
    let initial_models = reloadable_config
        .read()
        .ok()
        .map(|resolved| resolved.discovered_models.clone())
        .unwrap_or_default();
    let configured_config_snapshot = reloadable_config
        .read()
        .ok()
        .map(|resolved| Arc::new(RwLock::new(resolved.clone())));
    let application_state = ApplicationState {
        discovered_models: initial_models,
        reloadable_config: Some(reloadable_config),
        configured_config_snapshot,
        runtime_config_resolver: Some(runtime_config_resolver),
        ..ApplicationState::base(Arc::new(generation_executor))
    };

    application_router(application_state)
}

async fn health_check() -> &'static str {
    "ok"
}

async fn readiness_check(State(application_state): State<ApplicationState>) -> Response {
    let worker_health_snapshot = application_state
        .generation_executor
        .worker_health_snapshot();
    let readiness_body = worker_health_snapshot.status.as_str();

    if worker_health_snapshot.status.is_ready() {
        return (StatusCode::OK, readiness_body).into_response();
    }

    (StatusCode::SERVICE_UNAVAILABLE, readiness_body).into_response()
}

async fn astro_ssd_prompt_cache_stats(
    State(application_state): State<ApplicationState>,
) -> Response {
    let worker_health_snapshot = application_state
        .generation_executor
        .worker_health_snapshot();
    let astro_ssd_prompt_cache_summary = crate::AstroSsdPromptCacheSummary::from_worker_event(
        worker_health_snapshot.astro_ssd_prompt_cache_stats.as_ref(),
    );
    let pending_astro_ssd_prompt_cache_clear = worker_health_snapshot
        .pending_astro_ssd_prompt_cache_clear
        .as_ref()
        .map(|pending_clear| {
            serde_json::json!({
                "model_id": pending_clear.model_id,
            })
        });
    Json(serde_json::json!({
        "astro_ssd_prompt_cache_hits": astro_ssd_prompt_cache_summary.hits,
        "astro_ssd_prompt_cache_misses": astro_ssd_prompt_cache_summary.misses,
        "astro_ssd_prompt_cache_tokens_saved": astro_ssd_prompt_cache_summary.tokens_saved,
        "astro_ssd_prompt_cache_block_token_count": astro_ssd_prompt_cache_summary.block_token_count,
        "astro_ssd_prompt_cache_sequence_state_block_count": astro_ssd_prompt_cache_summary.sequence_state_block_count,
        "astro_ssd_prompt_cache_boundary_state_snapshot_count": astro_ssd_prompt_cache_summary.boundary_state_snapshot_count,
        "astro_ssd_prompt_cache_visual_embedding_count": astro_ssd_prompt_cache_summary.visual_embedding_count,
        "astro_ssd_prompt_cache_total_size_bytes": astro_ssd_prompt_cache_summary.total_size_bytes,
        "astro_ssd_prompt_cache_visual_embedding_total_size_bytes": astro_ssd_prompt_cache_summary.visual_embedding_total_size_bytes,
        "astro_ssd_prompt_cache_maximum_size_bytes": astro_ssd_prompt_cache_summary.maximum_size_bytes,
        "astro_ssd_prompt_cache_hit_rate": astro_ssd_prompt_cache_summary.hit_rate(),
        "astro_ssd_prompt_cache_visual_embedding_hits": astro_ssd_prompt_cache_summary.visual_embedding_hits,
        "astro_ssd_prompt_cache_visual_embedding_misses": astro_ssd_prompt_cache_summary.visual_embedding_misses,
        "astro_ssd_prompt_cache_visual_embedding_rows_loaded": astro_ssd_prompt_cache_summary.visual_embedding_rows_loaded,
        "astro_ssd_prompt_cache_partial_tail_hits": astro_ssd_prompt_cache_summary.partial_tail_hits,
        "pending_astro_ssd_prompt_cache_clear": pending_astro_ssd_prompt_cache_clear,
    }))
    .into_response()
}

fn completion_id_namespace() -> Arc<str> {
    let started_at_unix_nanoseconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration_since_epoch| duration_since_epoch.as_nanos())
        .unwrap_or_default();
    let process_id = std::process::id();
    let application_instance_id = NEXT_APPLICATION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
    Arc::from(format!(
        "{started_at_unix_nanoseconds:x}-{process_id:x}-{application_instance_id:x}"
    ))
}

pub(crate) fn allocate_chat_request_id(next_chat_request_id: &AtomicU64) -> Option<u64> {
    next_chat_request_id
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |current_request_id| {
            current_request_id.checked_add(1)
        })
        .ok()
}

/// Builds control-focused HTTP API variants with an empty test catalog.
pub fn build_application_with_full_control(
    worker_handle: WorkerHandle,
    reloadable_config: Arc<RwLock<ResolvedRuntimeConfig>>,
    runtime_config_resolver: ResolvedRuntimeConfigResolver,
    shutdown_controller: crate::shutdown_control::ShutdownController,
) -> Router {
    build_application_with_full_control_and_download_catalog(
        worker_handle,
        reloadable_config,
        runtime_config_resolver,
        shutdown_controller,
        DownloadCatalog::empty(),
    )
}

/// Builds the production HTTP API with its startup-validated catalog.
pub fn build_application_with_full_control_and_download_catalog(
    worker_handle: WorkerHandle,
    reloadable_config: Arc<RwLock<ResolvedRuntimeConfig>>,
    runtime_config_resolver: ResolvedRuntimeConfigResolver,
    shutdown_controller: crate::shutdown_control::ShutdownController,
    download_catalog: DownloadCatalog,
) -> Router {
    let initial_models = reloadable_config
        .read()
        .ok()
        .map(|resolved| resolved.discovered_models.clone())
        .unwrap_or_default();
    let configured_config_snapshot = reloadable_config
        .read()
        .ok()
        .map(|resolved| Arc::new(RwLock::new(resolved.clone())));
    let problem_report_desk =
        crate::problem_report_routes::registered_problem_report_desk(&download_catalog);
    let worker_executor = Arc::new(worker_handle.clone());
    let application_state = ApplicationState {
        worker_control: Some(worker_handle),
        download_catalog: Arc::new(download_catalog),
        discovered_models: initial_models,
        reloadable_config: Some(reloadable_config),
        configured_config_snapshot,
        runtime_config_resolver: Some(runtime_config_resolver),
        shutdown_controller: Some(shutdown_controller),
        problem_report_desk,
        ..ApplicationState::base(worker_executor)
    };

    application_router(application_state)
}

pub(crate) fn application_router(application_state: ApplicationState) -> Router {
    let supports_config_reload = application_state.reloadable_config.is_some()
        && application_state.runtime_config_resolver.is_some();
    let supports_shutdown = application_state.shutdown_controller.is_some();
    let supports_astro_ssd_prompt_cache_clear = application_state.worker_control.is_some();
    let supports_live_mlx_memory_control =
        supports_config_reload && application_state.worker_control.is_some();
    let router = core_api_routes();
    let router = router.merge(tracked_inference_routes(application_state.clone()));
    let router = router.merge(client_activity_control_routes());
    let router = capability_conditional_routes(
        router,
        supports_config_reload,
        supports_astro_ssd_prompt_cache_clear,
        supports_live_mlx_memory_control,
        supports_shutdown,
    );
    let router = crate::problem_report_routes::problem_report_routes(router);
    router
        .layer(canvas_cors_layer())
        // Outermost so DNS-rebound or malformed Host headers are refused
        // before CORS preflight handling or routing runs.
        .layer(axum::middleware::from_fn(
            crate::rest::loopback_browser_guard::refuse_non_loopback_host,
        ))
        .with_state(application_state)
}

/// The always-present routes: console/catalog/telemetry merges plus the
/// health, readiness, status, astro SSD prompt cache stats, model listing, and the three
/// body-budgeted text endpoints (OpenAI chat completions and responses, and
/// Anthropic messages).
fn core_api_routes() -> Router<ApplicationState> {
    Router::new()
        .merge(console_routes())
        .merge(library_catalog_routes())
        .merge(crate::library::library_reveal_routes())
        .merge(crate::library::library_removal_routes())
        .merge(library_download_routes())
        .merge(crate::library::model_updates::library_model_update_routes())
        .merge(crate::rest::config_reveal::config_reveal_routes())
        .merge(crate::rest::ngram::ngram_read_routes())
        .merge(system_telemetry_routes())
        .route("/health", get(health_check))
        .route("/ready", get(readiness_check))
        .route("/v1/status", get(status_check))
        .route(
            "/v1/clients/activity",
            get(crate::rest::clients::get_client_activity),
        )
        .route("/v1/skill", get(crate::rest::skill_guide::show_skill_guide))
        .route(
            "/v1/ssd-prompt-cache/stats",
            get(astro_ssd_prompt_cache_stats),
        )
        .route("/v1/experts/stats", get(crate::rest::experts::expert_stats))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{*model}", get(retrieve_model))
        // A count carries the same conversation payload as a Messages
        // request, so it takes the same body budget.
        .route(
            "/v1/messages/count_tokens",
            post(crate::rest::anthropic::count_tokens_endpoint::count_message_tokens)
                .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
                .layer(axum::middleware::from_fn(enforce_request_body_budget)),
        )
}

/// Inference endpoints wrapped in OS-verified peer attribution, live client
/// tracking, and the external-API pause switch (#3319).
fn tracked_inference_routes(application_state: ApplicationState) -> Router<ApplicationState> {
    let text_routes = Router::new()
        .route(
            "/v1/chat/completions",
            post(chat_endpoint::create_chat_completion)
                .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
                .layer(axum::middleware::from_fn(enforce_request_body_budget)),
        )
        .route(
            "/v1/responses",
            post(responses_endpoint::create_response)
                .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
                .layer(axum::middleware::from_fn(enforce_request_body_budget)),
        )
        // Anthropic-protocol agents send the same conversation payloads, so
        // the Messages endpoint takes the same portable body budget.
        .route(
            "/v1/messages",
            post(crate::rest::anthropic::messages_endpoint::create_message)
                .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
                .layer(axum::middleware::from_fn(enforce_request_body_budget)),
        );
    openai_generation_routes(text_routes).route_layer(axum::middleware::from_fn_with_state(
        application_state,
        crate::client_activity::http_middleware::track_inference_client_activity,
    ))
}

/// Observatory client-activity control actions behind the loopback origin guard.
fn client_activity_control_routes() -> Router<ApplicationState> {
    crate::rest::loopback_browser_guard::guard_local_control_router(
        Router::new()
            .merge(crate::rest::ngram::ngram_control_routes())
            .route(
                "/v1/requests/active/cancel",
                post(crate::rest::clients::cancel_active_request),
            )
            .route(
                "/v1/control/external-api",
                post(crate::rest::clients::update_external_api_control)
                    .layer(DefaultBodyLimit::max(4 * 1024)),
            ),
    )
}

/// The image-generation, embeddings, decisions and speech endpoints, each under the same
/// OpenAI request body budget as the text endpoints.
fn openai_generation_routes(router: Router<ApplicationState>) -> Router<ApplicationState> {
    let router = router.route(
        "/v1/images/generations",
        post(crate::rest::openai::image_generation_endpoint::create_image_generation)
            .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
            .layer(axum::middleware::from_fn(enforce_request_body_budget)),
    );
    let router = router.route(
        "/v1/embeddings",
        post(crate::rest::openai::embeddings_endpoint::create_embeddings)
            .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
            .layer(axum::middleware::from_fn(enforce_request_body_budget)),
    );
    let router = router.route(
        rest_contract::SYSTEM_ONE_ENDPOINT_PATH,
        post(crate::rest::system_one_endpoint::create_decisions)
            .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
            .layer(axum::middleware::from_fn(enforce_request_body_budget)),
    );
    let router = router.route(
        rest_contract::AUDIO_SPEECH_ENDPOINT_PATH,
        post(crate::rest::openai::speech_endpoint::create_speech)
            .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
            .layer(axum::middleware::from_fn(enforce_request_body_budget)),
    );
    router.route(
        rest_contract::AUDIO_TRANSCRIPTIONS_ENDPOINT_PATH,
        post(crate::rest::openai::transcription_endpoint::create_transcription)
            .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
            .layer(axum::middleware::from_fn(enforce_request_body_budget)),
    )
}

/// Adds each control-plane route only when the daemon was built with the
/// capability it exercises, mounted on a dedicated sub-router so every
/// handler sits behind the same-instance loopback guard structurally.
fn capability_conditional_routes(
    router: Router<ApplicationState>,
    supports_config_reload: bool,
    supports_astro_ssd_prompt_cache_clear: bool,
    supports_live_mlx_memory_control: bool,
    supports_shutdown: bool,
) -> Router<ApplicationState> {
    if !supports_config_reload
        && !supports_astro_ssd_prompt_cache_clear
        && !supports_live_mlx_memory_control
        && !supports_shutdown
    {
        return router;
    }
    let control_plane_router = crate::rest::loopback_browser_guard::guard_local_control_router(
        Router::new()
            .merge(config_control_routes(supports_config_reload))
            .merge(worker_control_routes(
                supports_astro_ssd_prompt_cache_clear,
                supports_live_mlx_memory_control,
                supports_shutdown,
            )),
    );
    router.merge(control_plane_router)
}

fn config_control_routes(supports_config_reload: bool) -> Router<ApplicationState> {
    if !supports_config_reload {
        return Router::new();
    }
    Router::new()
        .route(
            "/v1/config/reload",
            post(crate::rest::config_reload::reload_config),
        )
        .route(
            "/v1/config",
            get(crate::rest::config_document::read_config_document)
                .put(crate::rest::config_document::save_config_document)
                .layer(DefaultBodyLimit::max(MAXIMUM_CONFIG_DOCUMENT_REQUEST_BYTES)),
        )
        .route(
            "/v1/config/reset",
            post(crate::rest::config_document::reset_config_document)
                .layer(DefaultBodyLimit::max(4 * 1024)),
        )
        .route(
            "/v1/config/menu-bar",
            put(crate::rest::menu_bar_setting::update_menu_bar_setting)
                .layer(DefaultBodyLimit::max(4 * 1024)),
        )
}

fn worker_control_routes(
    supports_astro_ssd_prompt_cache_clear: bool,
    supports_live_mlx_memory_control: bool,
    supports_shutdown: bool,
) -> Router<ApplicationState> {
    let router = Router::new();
    // Both need a live worker to act on.
    let router = if supports_astro_ssd_prompt_cache_clear {
        router
            .route(
                "/v1/ssd-prompt-cache",
                delete(crate::rest::astro_ssd_prompt_cache_clear::clear_cache),
            )
            .route(
                "/v1/control/unload-model",
                post(crate::rest::model_unload::unload_model),
            )
    } else {
        router
    };
    let router = if supports_live_mlx_memory_control {
        router.route(
            "/v1/config/maximum-mlx-memory",
            put(crate::rest::maximum_mlx_memory::update_maximum_mlx_memory)
                .layer(DefaultBodyLimit::max(4 * 1024)),
        )
    } else {
        router
    };
    if supports_shutdown {
        router.route(
            "/v1/control/shutdown",
            post(crate::shutdown_control::request_daemon_shutdown),
        )
    } else {
        router
    }
}

/// The CORS policy for the Thin Talk canvas: it runs inside a WKWebView
/// served from the thintalk-asset:// shell scheme and calls this REST API
/// with GET/POST fetch requests. Only that shell origin and this instance's
/// exact loopback origin (never arbitrary local ports or mutating PUT/DELETE)
/// are admitted; Observatory is same-origin and does not need cross-origin CORS.
fn canvas_cors_layer() -> CorsLayer {
    CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(
            crate::rest::loopback_browser_guard::is_allowed_canvas_cors_origin,
        ))
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([header::CONTENT_TYPE])
        .max_age(Duration::from_secs(3600))
}
