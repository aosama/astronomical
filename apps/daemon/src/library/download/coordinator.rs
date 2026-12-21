//! Background ownership of the daemon-wide durable Library download: one
//! model downloads at a time, and the others asked for wait on the download
//! list that `queue_controls` keeps.

use std::{
    collections::BTreeMap,
    io,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use thiserror::Error;
use tokio::{
    sync::{Mutex, Notify},
    task::JoinHandle,
};

use crate::DaemonPerformanceAttributionLog;
use crate::WorkerHandle;
use crate::library::download::queue::{
    DownloadQueueStore, DownloadQueueStoreError, QueueDiskShortfall,
};
use crate::library::model_folder_trash::{MacTrashCommand, ModelFolderTrash};
use crate::library::model_updates::{ModelUpdateStore, store::current_unix_millis};
use crate::library::{
    DiskCapacityQuery, DownloadCatalog, DownloadCatalogEntry, DownloadDiskPreflight,
    DownloadExecutablePreflightError, DownloadJob, DownloadJobPublicErrorCode, DownloadJobState,
    DownloadJobStore, DownloadJobStoreError, DownloadManifestPreflight,
    DownloadManifestPreflightError, DownloadPayloadTransfer, DownloadPayloadTransferOutcome,
    DownloadProgressSnapshot, DownloadPublication, DownloadPublicationRefresh,
    DownloadTransferControl, HubPayloadTransport, HubTransport, HuggingFaceHub, yields_library_to,
};
use approved_update_replacement::unload_idle_target_model_before_replace;

#[derive(Clone)]
struct SharedDiskCapacityQuery(Arc<dyn DiskCapacityQuery>);

impl DiskCapacityQuery for SharedDiskCapacityQuery {
    fn available_space_bytes(&self, existing_same_volume_path: &Path) -> io::Result<u64> {
        self.0.available_space_bytes(existing_same_volume_path)
    }
}

struct ProgressPublishingRefresh {
    discovery_refresh: Arc<dyn DownloadPublicationRefresh>,
    progress_snapshot: DownloadProgressSnapshot,
    publishing_job: DownloadJob,
}

impl DownloadPublicationRefresh for ProgressPublishingRefresh {
    fn refresh(
        &self,
        published_directory: &Path,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        // The destination exists at this boundary, so user interfaces may now report publishing
        // without racing ahead of the atomic staging rename.
        self.progress_snapshot.publish(self.publishing_job.clone());
        self.discovery_refresh.refresh(published_directory)
    }

    fn refresh_after_removal(&self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.discovery_refresh.refresh_after_removal()
    }
}

/// Coordinates REST and command-line controls with one restart-safe
/// background download and the list of models waiting after it.
pub struct LibraryDownloadCoordinator {
    download_catalog: Arc<DownloadCatalog>,
    job_store: DownloadJobStore,
    capacity_query: SharedDiskCapacityQuery,
    metadata_transport: Arc<dyn HubTransport>,
    payload_transport: Arc<dyn HubPayloadTransport>,
    discovery_refresh: Arc<dyn DownloadPublicationRefresh>,
    attribution_log: DaemonPerformanceAttributionLog,
    active_task: Mutex<Option<JoinHandle<()>>>,
    active_control: Mutex<Option<DownloadTransferControl>>,
    /// The model the running task works on. Its job file is written a moment
    /// after the task starts, so until then this is the only record of which
    /// model holds the Library.
    active_huggingface_id: Mutex<Option<String>>,
    command_lock: Mutex<()>,
    validated_publications: Arc<Mutex<BTreeMap<String, String>>>,
    model_folder_trash: Arc<dyn ModelFolderTrash>,
    worker_control: Option<WorkerHandle>,
    model_update_store: Option<ModelUpdateStore>,
    progress_snapshot: DownloadProgressSnapshot,
    queue_store: DownloadQueueStore,
    /// Woken whenever a download ends or the list gains a model while the
    /// Library is free, so the queue driver starts the next model.
    queue_wakeup: Arc<Notify>,
    /// Both the daemon and its application builders start the queue driver,
    /// so starting it twice must not run two loops.
    queue_driver_started: std::sync::atomic::AtomicBool,
}

#[derive(Debug, Error)]
pub enum LibraryDownloadCoordinatorError {
    #[error("another Library download is active")]
    LibraryBusy,
    #[error("the requested model is not in the release catalog")]
    CatalogEntryNotFound,
    #[error("no resumable Library download exists")]
    JobNotFound,
    #[error("durable Library state failed: {0}")]
    JobStore(#[from] DownloadJobStoreError),
    #[error("Library background task failed: {0}")]
    BackgroundTask(#[from] tokio::task::JoinError),
    #[error("the download list would not fit on the disk: {} bytes needed, {} free", .0.required_bytes, .0.available_bytes)]
    QueueDoesNotFit(QueueDiskShortfall),
    #[error("the download list could not be saved: {0}")]
    QueueStore(#[from] DownloadQueueStoreError),
}

impl LibraryDownloadCoordinator {
    #[must_use]
    pub fn new(
        download_catalog: Arc<DownloadCatalog>,
        models_directory: PathBuf,
        capacity_query: Arc<dyn DiskCapacityQuery>,
        metadata_transport: Arc<dyn HubTransport>,
        payload_transport: Arc<dyn HubPayloadTransport>,
        discovery_refresh: Arc<dyn DownloadPublicationRefresh>,
        attribution_log: DaemonPerformanceAttributionLog,
    ) -> Self {
        Self {
            download_catalog,
            job_store: DownloadJobStore::new(models_directory.clone()),
            queue_store: DownloadQueueStore::new(models_directory),
            queue_wakeup: Arc::new(Notify::new()),
            queue_driver_started: std::sync::atomic::AtomicBool::new(false),
            capacity_query: SharedDiskCapacityQuery(capacity_query),
            metadata_transport,
            payload_transport,
            discovery_refresh,
            attribution_log,
            active_task: Mutex::new(None),
            active_control: Mutex::new(None),
            active_huggingface_id: Mutex::new(None),
            command_lock: Mutex::new(()),
            validated_publications: Arc::new(Mutex::new(BTreeMap::new())),
            model_folder_trash: Arc::new(MacTrashCommand::new()),
            worker_control: None,
            model_update_store: None,
            progress_snapshot: DownloadProgressSnapshot::new(),
        }
    }

    /// Configures Trash-backed replacement, idle model unloading before swap,
    /// and post-update reminder cleanup for approved Hugging Face updates.
    #[must_use]
    pub fn with_replacement_support(
        mut self,
        model_folder_trash: Arc<dyn ModelFolderTrash>,
        worker_control: Option<WorkerHandle>,
        model_update_store: Option<ModelUpdateStore>,
    ) -> Self {
        self.model_folder_trash = model_folder_trash;
        self.worker_control = worker_control;
        self.model_update_store = model_update_store;
        self
    }

    #[must_use]
    pub fn models_directory(&self) -> &Path {
        self.job_store.models_directory()
    }

    #[must_use]
    pub fn discovery_refresh(&self) -> Arc<dyn DownloadPublicationRefresh> {
        Arc::clone(&self.discovery_refresh)
    }

    /// Free bytes on the disk holding the models folder, from the same reading
    /// the download list admits models against, or `None` when it cannot be
    /// read. The Models page shows it beside the memory figure.
    #[must_use]
    pub fn models_directory_free_bytes(&self) -> Option<u64> {
        self.capacity_query
            .available_space_bytes(self.job_store.models_directory())
            .ok()
    }

    pub async fn recover_startup_state(&self) -> Result<(), LibraryDownloadCoordinatorError> {
        let _command_guard = self.command_lock.lock().await;
        self.remove_empty_staging_folders_best_effort().await;
        let job_store = self.job_store.clone();
        // Two failure layers: the join fails only when the blocking task
        // panicked or was aborted; the inner Result is the recovery outcome.
        let recovery_join = tokio::task::spawn_blocking(move || match job_store.load() {
            Ok(Some(download_job)) if download_job.state() == DownloadJobState::Publishing => {
                Ok(Some(download_job))
            }
            Ok(_) => job_store.load_recovering_interrupted_job(current_unix_millis()),
            Err(error) => Err(error),
        })
        .await;
        let recovery_outcome = match recovery_join {
            Ok(recovery_outcome) => recovery_outcome,
            Err(join_error) => {
                return Err(LibraryDownloadCoordinatorError::BackgroundTask(join_error));
            }
        };
        let recovered_job = recovery_outcome?;
        if recovered_job.is_some_and(|job| job.state() == DownloadJobState::Publishing) {
            self.spawn_publication_task().await?;
        }
        Ok(())
    }

    /// Clears empty staging folders left by earlier versions. It is housekeeping, so a failure
    /// is logged and startup carries on.
    async fn remove_empty_staging_folders_best_effort(&self) {
        let job_store = self.job_store.clone();
        let cleanup_join =
            tokio::task::spawn_blocking(move || job_store.remove_empty_staging_folders()).await;
        match cleanup_join {
            Ok(Ok(())) => {}
            Ok(Err(cleanup_error)) => {
                tracing::warn!(
                    %cleanup_error,
                    models_directory = %self.job_store.models_directory().display(),
                    "could not remove empty download staging folders"
                );
            }
            Err(join_error) => {
                tracing::warn!(%join_error, "the staging folder cleanup task panicked or was cancelled");
            }
        }
    }

    pub async fn current_job(
        &self,
    ) -> Result<Option<DownloadJob>, LibraryDownloadCoordinatorError> {
        if self.has_active_task().await
            && let Some(download_job) = self.progress_snapshot.current()
        {
            return Ok(Some(download_job));
        }
        let job_store = self.job_store.clone();
        let load_join = tokio::task::spawn_blocking(move || job_store.load()).await;
        let load_outcome = match load_join {
            Ok(load_outcome) => load_outcome,
            Err(join_error) => {
                return Err(LibraryDownloadCoordinatorError::BackgroundTask(join_error));
            }
        };
        Ok(load_outcome?)
    }

    pub async fn validated_publications_snapshot(&self) -> BTreeMap<String, String> {
        self.validated_publications.lock().await.clone()
    }

    #[must_use]
    pub fn destination_directory(&self, huggingface_id: &str) -> PathBuf {
        self.job_store.models_directory().join(huggingface_id)
    }

    pub async fn resume(&self) -> Result<(), LibraryDownloadCoordinatorError> {
        let _command_guard = self.command_lock.lock().await;
        self.clear_finished_task().await;
        if self.has_active_task().await {
            return Err(LibraryDownloadCoordinatorError::LibraryBusy);
        }
        let download_job = self
            .current_job()
            .await?
            .ok_or(LibraryDownloadCoordinatorError::JobNotFound)?;
        if download_job.state() == DownloadJobState::Publishing {
            return self.spawn_publication_task().await;
        }
        if !matches!(
            download_job.state(),
            DownloadJobState::Paused | DownloadJobState::Failed
        ) {
            return Err(LibraryDownloadCoordinatorError::LibraryBusy);
        }
        let catalog_entry = self.resolve_entry_for_job(&download_job)?;
        let replace_existing = download_job.replace_existing();
        self.spawn_download_task(catalog_entry, replace_existing)
            .await;
        Ok(())
    }

    fn resolve_entry_for_job(
        &self,
        download_job: &DownloadJob,
    ) -> Result<DownloadCatalogEntry, LibraryDownloadCoordinatorError> {
        let catalog_entry = self
            .download_catalog
            .entries()
            .iter()
            .find(|catalog_entry| catalog_entry.huggingface_id() == download_job.huggingface_id())
            .cloned()
            .ok_or(LibraryDownloadCoordinatorError::CatalogEntryNotFound)?;
        if catalog_entry.revision() == download_job.revision() {
            return Ok(catalog_entry);
        }
        if download_job.replace_existing() {
            return catalog_entry
                .with_revision(download_job.revision().to_owned())
                .map(|entry| entry.with_approximate_size_bytes(download_job.bytes_total()))
                .map_err(|_| LibraryDownloadCoordinatorError::CatalogEntryNotFound);
        }
        Err(LibraryDownloadCoordinatorError::CatalogEntryNotFound)
    }

    pub async fn pause(&self) -> Result<DownloadJob, LibraryDownloadCoordinatorError> {
        let _command_guard = self.command_lock.lock().await;
        self.abort_active_task().await;
        let job_store = self.job_store.clone();
        let pause_join =
            tokio::task::spawn_blocking(move || job_store.pause_current_job(current_unix_millis()))
                .await;
        let pause_outcome = match pause_join {
            Ok(pause_outcome) => pause_outcome,
            Err(join_error) => {
                return Err(LibraryDownloadCoordinatorError::BackgroundTask(join_error));
            }
        };
        pause_outcome?.ok_or(LibraryDownloadCoordinatorError::JobNotFound)
    }

    pub async fn cancel(&self) -> Result<bool, LibraryDownloadCoordinatorError> {
        let _command_guard = self.command_lock.lock().await;
        self.abort_active_task().await;
        let removal_outcome = self.remove_current_job().await;
        // Cancelling stops only this model; the list moves on to the next.
        self.queue_wakeup.notify_one();
        removal_outcome
    }

    /// Removes the current job and its staged bytes; the caller holds the
    /// command lock and has stopped any task working on it.
    async fn remove_current_job(&self) -> Result<bool, LibraryDownloadCoordinatorError> {
        let job_store = self.job_store.clone();
        let cancel_join = tokio::task::spawn_blocking(move || job_store.cancel_current_job()).await;
        let cancel_outcome = match cancel_join {
            Ok(cancel_outcome) => cancel_outcome,
            Err(join_error) => {
                return Err(LibraryDownloadCoordinatorError::BackgroundTask(join_error));
            }
        };
        Ok(cancel_outcome?)
    }

    /// Frees the Library for a fresh download of `huggingface_id`, or refuses
    /// while a task runs or a job that may not be replaced remains.
    async fn make_room_for(
        &self,
        huggingface_id: &str,
    ) -> Result<(), LibraryDownloadCoordinatorError> {
        if self.has_active_task().await {
            return Err(LibraryDownloadCoordinatorError::LibraryBusy);
        }
        self.discard_failed_job_of_another_model(huggingface_id)
            .await?;
        if self.current_job().await?.is_some() {
            return Err(LibraryDownloadCoordinatorError::LibraryBusy);
        }
        Ok(())
    }

    async fn discard_failed_job_of_another_model(
        &self,
        requested_huggingface_id: &str,
    ) -> Result<(), LibraryDownloadCoordinatorError> {
        let Some(existing_job) = self.current_job().await? else {
            return Ok(());
        };
        if yields_library_to(
            existing_job.huggingface_id(),
            existing_job.state(),
            requested_huggingface_id,
        ) {
            // The person chose another model over resuming this one; record
            // what was discarded, since its staged bytes go with it.
            tracing::info!(
                discarded_model = existing_job.huggingface_id(),
                discarded_bytes = existing_job.bytes_completed(),
                requested_model = requested_huggingface_id,
                "Library discarded a failed download to start another model"
            );
            self.remove_current_job().await?;
        }
        Ok(())
    }

    pub(super) async fn spawn_download_task(
        &self,
        catalog_entry: DownloadCatalogEntry,
        replace_existing: bool,
    ) {
        self.progress_snapshot.clear();
        let transfer_control = DownloadTransferControl::new();
        *self.active_control.lock().await = Some(transfer_control.clone());
        *self.active_huggingface_id.lock().await = Some(catalog_entry.huggingface_id().to_owned());
        let catalog_revision = self
            .download_catalog
            .entries()
            .iter()
            .find(|entry| entry.huggingface_id() == catalog_entry.huggingface_id())
            .map(|entry| entry.revision().to_owned());
        let task_dependencies = DownloadTaskDependencies {
            job_store: self.job_store.clone(),
            capacity_query: self.capacity_query.clone(),
            metadata_transport: Arc::clone(&self.metadata_transport),
            payload_transport: Arc::clone(&self.payload_transport),
            discovery_refresh: Arc::clone(&self.discovery_refresh),
            attribution_log: self.attribution_log.clone(),
            transfer_control,
            validated_publications: Arc::clone(&self.validated_publications),
            model_folder_trash: Arc::clone(&self.model_folder_trash),
            worker_control: self.worker_control.clone(),
            model_update_store: self.model_update_store.clone(),
            catalog_revision,
            progress_snapshot: self.progress_snapshot.clone(),
        };
        let queue_wakeup = Arc::clone(&self.queue_wakeup);
        *self.active_task.lock().await = Some(tokio::spawn(async move {
            if let Err(download_error) =
                run_download(catalog_entry, replace_existing, task_dependencies).await
            {
                tracing::warn!(error = %download_error, "Library download stopped");
            }
            queue_wakeup.notify_one();
        }));
    }

    async fn spawn_publication_task(&self) -> Result<(), LibraryDownloadCoordinatorError> {
        let publishing_job = self
            .current_job()
            .await?
            .ok_or(LibraryDownloadCoordinatorError::JobNotFound)?;
        let huggingface_id = publishing_job.huggingface_id().to_owned();
        let revision = publishing_job.revision().to_owned();
        let replace_existing = publishing_job.replace_existing();
        *self.active_huggingface_id.lock().await = Some(huggingface_id.clone());
        let publication =
            DownloadPublication::new(self.job_store.clone(), self.attribution_log.clone());
        let discovery_refresh = Arc::new(ProgressPublishingRefresh {
            discovery_refresh: Arc::clone(&self.discovery_refresh),
            progress_snapshot: self.progress_snapshot.clone(),
            publishing_job,
        });
        let validated_publications = Arc::clone(&self.validated_publications);
        let model_folder_trash = Arc::clone(&self.model_folder_trash);
        let worker_control = self.worker_control.clone();
        let model_update_store = self.model_update_store.clone();
        let catalog_revision = self
            .download_catalog
            .entries()
            .iter()
            .find(|entry| entry.huggingface_id() == huggingface_id)
            .map(|entry| entry.revision().to_owned());
        let queue_wakeup = Arc::clone(&self.queue_wakeup);
        *self.active_task.lock().await = Some(tokio::spawn(async move {
            if replace_existing
                && let Err(busy_error) = unload_idle_target_model_before_replace(
                    worker_control.as_ref(),
                    &huggingface_id,
                )
                .await
            {
                tracing::warn!(error = %busy_error, "Library replacement deferred while model is active");
                queue_wakeup.notify_one();
                return;
            }
            let trash_for_publish = replace_existing.then_some(model_folder_trash);
            match publication
                .publish_with_trash(discovery_refresh, trash_for_publish)
                .await
            {
                Ok(_) => {
                    validated_publications
                        .lock()
                        .await
                        .insert(huggingface_id.clone(), revision.clone());
                    if let Some(update_store) = model_update_store {
                        update_store.clear_after_publication(
                            &huggingface_id,
                            &revision,
                            catalog_revision.as_deref(),
                        );
                    }
                }
                Err(publication_error) => {
                    tracing::warn!(error = %publication_error, "Library publication recovery stopped");
                }
            }
            queue_wakeup.notify_one();
        }));
        Ok(())
    }

    async fn abort_active_task(&self) {
        if let Some(transfer_control) = self.active_control.lock().await.take() {
            transfer_control.request_pause();
        }
        if let Some(mut active_task) = self.active_task.lock().await.take() {
            // Give the transfer loop a chance to synchronize its open file before cancellation;
            // the fallback remains bounded so an unresponsive transport cannot block controls.
            if tokio::time::timeout(Duration::from_secs(1), &mut active_task)
                .await
                .is_err()
            {
                active_task.abort();
                let _task_outcome = active_task.await;
            }
        }
    }

    async fn clear_finished_task(&self) {
        let mut active_task = self.active_task.lock().await;
        if active_task.as_ref().is_some_and(JoinHandle::is_finished) {
            let finished_task = active_task.take();
            drop(active_task);
            if let Some(finished_task) = finished_task {
                let _task_outcome = finished_task.await;
            }
            *self.active_control.lock().await = None;
        }
    }

    async fn has_active_task(&self) -> bool {
        self.active_task
            .lock()
            .await
            .as_ref()
            .is_some_and(|active_task| !active_task.is_finished())
    }
}

struct DownloadTaskDependencies {
    job_store: DownloadJobStore,
    capacity_query: SharedDiskCapacityQuery,
    metadata_transport: Arc<dyn HubTransport>,
    payload_transport: Arc<dyn HubPayloadTransport>,
    discovery_refresh: Arc<dyn DownloadPublicationRefresh>,
    attribution_log: DaemonPerformanceAttributionLog,
    transfer_control: DownloadTransferControl,
    validated_publications: Arc<Mutex<BTreeMap<String, String>>>,
    model_folder_trash: Arc<dyn ModelFolderTrash>,
    worker_control: Option<WorkerHandle>,
    model_update_store: Option<ModelUpdateStore>,
    catalog_revision: Option<String>,
    progress_snapshot: DownloadProgressSnapshot,
}

async fn run_download(
    catalog_entry: DownloadCatalogEntry,
    replace_existing: bool,
    dependencies: DownloadTaskDependencies,
) -> Result<(), String> {
    let timestamp = current_unix_millis();
    let preflight = DownloadManifestPreflight::new(
        dependencies.job_store.clone(),
        DownloadDiskPreflight::new(dependencies.capacity_query.clone()),
        HuggingFaceHub::new(Arc::clone(&dependencies.metadata_transport)),
        dependencies.attribution_log.clone(),
    );
    if let Err(preflight_error) = preflight
        .prepare_with_replacement(
            &catalog_entry,
            timestamp,
            timestamp,
            timestamp,
            replace_existing,
        )
        .await
    {
        persist_preflight_failure(
            &dependencies.job_store,
            preflight_public_error(&preflight_error),
        )
        .await;
        return Err(preflight_error.to_string());
    }
    if approved_update_replacement::try_adopt_matching_published_directory_before_transfer(
        &catalog_entry,
        dependencies.job_store.clone(),
        Arc::clone(&dependencies.discovery_refresh),
        &dependencies.validated_publications,
        dependencies.model_update_store.as_ref(),
        dependencies.catalog_revision.as_deref(),
        &dependencies.progress_snapshot,
    )
    .await?
    {
        return Ok(());
    }
    let transfer = DownloadPayloadTransfer::with_progress_snapshot(
        dependencies.job_store.clone(),
        dependencies.payload_transport,
        dependencies.attribution_log.clone(),
        dependencies.transfer_control,
        dependencies.progress_snapshot.clone(),
    );
    match transfer.resume(current_unix_millis()).await {
        Ok(DownloadPayloadTransferOutcome::Paused(_)) => Ok(()),
        Ok(DownloadPayloadTransferOutcome::ReadyToPublish(publishing_job)) => {
            approved_update_replacement::publish_ready_download(
                &catalog_entry,
                publishing_job,
                approved_update_replacement::ReadyPublicationContext {
                    job_store: dependencies.job_store,
                    discovery_refresh: dependencies.discovery_refresh,
                    attribution_log: dependencies.attribution_log,
                    validated_publications: dependencies.validated_publications,
                    model_folder_trash: dependencies.model_folder_trash,
                    worker_control: dependencies.worker_control,
                    model_update_store: dependencies.model_update_store,
                    catalog_revision: dependencies.catalog_revision,
                    progress_snapshot: dependencies.progress_snapshot,
                },
            )
            .await
        }
        Err(transfer_error) => Err(transfer_error.to_string()),
    }
}

fn preflight_public_error(
    preflight_error: &DownloadManifestPreflightError,
) -> DownloadJobPublicErrorCode {
    match preflight_error {
        DownloadManifestPreflightError::Disk(_) => DownloadJobPublicErrorCode::InsufficientDisk,
        DownloadManifestPreflightError::Hub(hub_error) => hub_preflight_public_error(hub_error),
        DownloadManifestPreflightError::ExecutableIdentity(gate_error) => match gate_error {
            DownloadExecutablePreflightError::NotExecutable(_) => {
                DownloadJobPublicErrorCode::ModelNotExecutable
            }
            // A gate retrieval failure is a transport problem, not a verdict about the model,
            // so it keeps the same public surface as any other preflight Hub failure.
            DownloadExecutablePreflightError::Hub(hub_error) => {
                hub_preflight_public_error(hub_error)
            }
        },
        _ => DownloadJobPublicErrorCode::DownloadFailed,
    }
}

fn hub_preflight_public_error(
    hub_error: &crate::library::HuggingFaceHubError,
) -> DownloadJobPublicErrorCode {
    if matches!(
        hub_error,
        crate::library::HuggingFaceHubError::DownloadGated
    ) {
        DownloadJobPublicErrorCode::DownloadGated
    } else {
        DownloadJobPublicErrorCode::DownloadFailed
    }
}

async fn persist_preflight_failure(
    job_store: &DownloadJobStore,
    error_code: DownloadJobPublicErrorCode,
) {
    let job_store = job_store.clone();
    let failure_outcome = tokio::task::spawn_blocking(move || {
        let timestamp = current_unix_millis();
        let Some(mut failed_job) = job_store.pause_current_job(timestamp)? else {
            return Ok::<(), DownloadJobStoreError>(());
        };
        failed_job.mark_failed(error_code, timestamp)?;
        job_store.replace_current(&failed_job)
    })
    .await;
    if let Ok(Err(failure_error)) = failure_outcome {
        tracing::warn!(error = %failure_error, "Library failure state could not be persisted");
    }
}

// A child of the coordinator rather than its own module under `download/`:
// removal and update replacement must share the coordinator's private command
// lock, job store and validated publications, which a sibling module could not
// reach.
#[path = "approved_update_replacement.rs"]
pub(crate) mod approved_update_replacement;
#[path = "installed_model_removal.rs"]
pub(crate) mod installed_model_removal;
#[path = "queue_controls.rs"]
pub(crate) mod queue_controls;

#[cfg(test)]
#[path = "coordinator_free_space_tests.rs"]
mod coordinator_free_space_tests;
