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
    DiskCapacityQuery, DownloadCatalog, DownloadCatalogEntry, DownloadJob, DownloadJobState,
    DownloadJobStore, DownloadJobStoreError, DownloadProgressSnapshot, DownloadPublicationRefresh,
    DownloadTransferControl, HubPayloadTransport, HubTransport, yields_library_to,
};
use coordinator_tasks::ProgressPublishingRefresh;

#[derive(Clone)]
struct SharedDiskCapacityQuery(Arc<dyn DiskCapacityQuery>);

impl DiskCapacityQuery for SharedDiskCapacityQuery {
    fn available_space_bytes(&self, existing_same_volume_path: &Path) -> io::Result<u64> {
        self.0.available_space_bytes(existing_same_volume_path)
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

// Children of the coordinator rather than sibling modules under `download/`:
// background task spawning, removal, and update replacement share the
// coordinator's private command lock, job store, and validated publications.
#[path = "approved_update_replacement.rs"]
pub(crate) mod approved_update_replacement;
#[path = "coordinator_tasks.rs"]
mod coordinator_tasks;
#[path = "installed_model_removal.rs"]
pub(crate) mod installed_model_removal;
#[path = "queue_controls.rs"]
pub(crate) mod queue_controls;

#[cfg(test)]
#[path = "coordinator_free_space_tests.rs"]
mod coordinator_free_space_tests;
