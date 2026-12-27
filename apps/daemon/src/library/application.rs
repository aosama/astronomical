//! Application builders that install the daemon-owned Library download boundary.

use std::sync::{Arc, RwLock, atomic::AtomicU64};

use axum::Router;

use crate::{
    ResolvedRuntimeConfig, ResolvedRuntimeConfigResolver, WorkerHandle, WorkerRequestExecutor,
    application::{ApplicationState, application_router},
    library::{
        DownloadCatalog, LibraryDownloadCoordinator,
        model_folder_trash::{MacTrashCommand, ModelFolderTrash},
    },
};

/// Dependencies required to construct the production REST router with Library
/// downloads, config reload, ANE prewarm wakeup, and Hugging Face model updates.
pub struct ProductionLibraryApplicationServices {
    pub worker_handle: WorkerHandle,
    pub next_chat_request_id: Arc<AtomicU64>,
    pub reloadable_config: Arc<RwLock<ResolvedRuntimeConfig>>,
    pub runtime_config_resolver: ResolvedRuntimeConfigResolver,
    pub shutdown_controller: crate::shutdown_control::ShutdownController,
    pub download_catalog: Arc<DownloadCatalog>,
    pub library_download_coordinator: Arc<LibraryDownloadCoordinator>,
    pub neural_engine_prewarm_wakeup: Arc<tokio::sync::Notify>,
    pub neural_engine_prewarm_in_flight: Arc<RwLock<Option<String>>>,
    pub model_update_store: crate::library::model_updates::ModelUpdateStore,
    pub model_update_hub: crate::library::HuggingFaceHub,
    pub client_activity_monitor: Arc<crate::client_activity::ClientActivityMonitor>,
}

pub fn build_application_with_full_control_and_library_download(
    services: ProductionLibraryApplicationServices,
) -> Router {
    services.library_download_coordinator.start_queue_driver();
    let initial_models = services
        .reloadable_config
        .read()
        .ok()
        .map(|resolved| resolved.discovered_models.clone())
        .unwrap_or_default();
    let configured_config_snapshot = services
        .reloadable_config
        .read()
        .ok()
        .map(|resolved| Arc::new(RwLock::new(resolved.clone())));
    let problem_report_desk =
        crate::problem_report_routes::registered_problem_report_desk(&services.download_catalog);
    let worker_executor = Arc::new(services.worker_handle.clone());
    application_router(ApplicationState {
        completion_id_namespace: Arc::from("library-production"),
        next_chat_request_id: services.next_chat_request_id,
        worker_control: Some(services.worker_handle),
        download_catalog: services.download_catalog,
        library_download_coordinator: Some(services.library_download_coordinator),
        discovered_models: initial_models,
        reloadable_config: Some(services.reloadable_config),
        configured_config_snapshot,
        runtime_config_resolver: Some(services.runtime_config_resolver),
        shutdown_controller: Some(services.shutdown_controller),
        problem_report_desk,
        neural_engine_prewarm_wakeup: Some(services.neural_engine_prewarm_wakeup),
        neural_engine_prewarm_in_flight: services.neural_engine_prewarm_in_flight,
        model_update_store: services.model_update_store,
        model_update_hub: Some(services.model_update_hub),
        client_activity_monitor: services.client_activity_monitor,
        ..ApplicationState::base(worker_executor)
    })
}

pub fn build_application_with_library_download(
    generation_executor: impl WorkerRequestExecutor,
    download_catalog: Arc<DownloadCatalog>,
    library_download_coordinator: Arc<LibraryDownloadCoordinator>,
) -> Router {
    build_application_with_library_download_and_trash(
        generation_executor,
        download_catalog,
        library_download_coordinator,
        Arc::new(MacTrashCommand::new()),
    )
}

/// The Library test application with a chosen Trash mover, so removal tests
/// never touch the real Trash.
pub fn build_application_with_library_download_and_trash(
    generation_executor: impl WorkerRequestExecutor,
    download_catalog: Arc<DownloadCatalog>,
    library_download_coordinator: Arc<LibraryDownloadCoordinator>,
    model_folder_trash: Arc<dyn ModelFolderTrash>,
) -> Router {
    library_download_coordinator.start_queue_driver();
    let discovered_models = config::discover_models(&[library_download_coordinator
        .models_directory()
        .to_path_buf()])
    .map(|directory_scans| {
        directory_scans
            .into_iter()
            .flat_map(|directory_scan| directory_scan.discovered_models)
            .collect()
    })
    .unwrap_or_default();
    application_router(ApplicationState {
        completion_id_namespace: Arc::from("library-test"),
        download_catalog,
        library_download_coordinator: Some(library_download_coordinator),
        model_folder_trash,
        discovered_models,
        ..ApplicationState::base(Arc::new(generation_executor))
    })
}
