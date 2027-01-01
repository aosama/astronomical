//! Approved Hugging Face model update replacement: enqueuing an immediate
//! replacement download and waiting calmly for an active worker to become idle
//! before unloading the old folder for Trash-backed swap.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::Mutex;

use crate::library::{
    DownloadCatalogEntry, DownloadEnqueueOutcome, DownloadJob, DownloadJobState, DownloadJobStore,
    DownloadProgressSnapshot, DownloadPublication, DownloadPublicationRefresh,
};
use crate::{
    ChatGenerationExecutor, DaemonPerformanceAttributionLog, ModelFolderTrash, ModelUpdateStore,
    WorkerActivity, WorkerHandle,
};

use super::{
    LibraryDownloadCoordinator, LibraryDownloadCoordinatorError, ProgressPublishingRefresh,
};

const REPLACEMENT_UNLOAD_POLL_INTERVAL: Duration = Duration::from_millis(250);
const REPLACEMENT_UNLOAD_WAIT_LIMIT: Duration = Duration::from_secs(60);

impl LibraryDownloadCoordinator {
    /// Starts an immediate replacement download for a verified newer revision
    /// of an already-installed catalog model. The older folder stays usable
    /// while the new revision stages and verifies, then moves to the Trash
    /// immediately before atomic publication.
    pub async fn start_approved_update(
        &self,
        updated_entry: DownloadCatalogEntry,
    ) -> Result<DownloadEnqueueOutcome, LibraryDownloadCoordinatorError> {
        let _command_guard = self.command_lock.lock().await;
        self.clear_finished_task().await;
        let huggingface_id = updated_entry.huggingface_id().to_owned();
        let has_active_task = self.has_active_task().await;
        let running_huggingface_id = if has_active_task {
            self.active_huggingface_id.lock().await.clone()
        } else {
            None
        };
        if running_huggingface_id.as_deref() == Some(huggingface_id.as_str()) {
            return Ok(DownloadEnqueueOutcome::Started);
        }
        if has_active_task {
            return Err(LibraryDownloadCoordinatorError::LibraryBusy);
        }
        if let Some(existing_job) = self.current_job().await?
            && existing_job.huggingface_id() == huggingface_id
        {
            if existing_job.revision() == updated_entry.revision() {
                if existing_job.state() == DownloadJobState::Publishing {
                    self.spawn_publication_task().await?;
                    return Ok(DownloadEnqueueOutcome::Started);
                }
                if matches!(
                    existing_job.state(),
                    DownloadJobState::Paused | DownloadJobState::Failed
                ) {
                    self.spawn_download_task(updated_entry, true).await;
                    return Ok(DownloadEnqueueOutcome::Started);
                }
            }
            self.remove_current_job().await?;
        }
        self.make_room_for(&huggingface_id).await?;
        let mut download_queue = self.queue_store.load();
        download_queue.remove(&huggingface_id);
        self.queue_store.save(&download_queue)?;
        self.spawn_download_task(updated_entry, true).await;
        Ok(DownloadEnqueueOutcome::Started)
    }
}

/// Releases the worker's open files on the model being replaced once idle.
/// If a request is mid-reply when verification finishes, waits calmly for a
/// short window until the worker becomes idle before unloading; if still busy,
/// refuses the swap so verified staging stays intact for retry.
pub(super) async fn unload_idle_target_model_before_replace(
    worker_control: Option<&WorkerHandle>,
    huggingface_id: &str,
) -> Result<(), String> {
    let Some(worker_handle) = worker_control else {
        return Ok(());
    };
    let target_model_id = config::leaf_model_id(huggingface_id);
    let wait_deadline = tokio::time::Instant::now() + REPLACEMENT_UNLOAD_WAIT_LIMIT;
    loop {
        let snapshot = worker_handle.worker_health_snapshot();
        let is_target_loaded = snapshot.ready_model_id.as_deref() == Some(target_model_id);
        let is_target_loading = snapshot
            .model_load_in_flight
            .as_ref()
            .and_then(|load| load.model_id.as_deref())
            == Some(target_model_id);
        if !is_target_loaded && !is_target_loading {
            return Ok(());
        }
        if !is_target_loading && snapshot.activity == WorkerActivity::Idle {
            break;
        }
        if tokio::time::Instant::now() >= wait_deadline {
            return Err(format!(
                "cannot replace {target_model_id} while it is actively loading or serving a request"
            ));
        }
        tokio::time::sleep(REPLACEMENT_UNLOAD_POLL_INTERVAL).await;
    }
    worker_handle.unload_model().await.map_err(|error| {
        format!("could not unload {target_model_id} before replacement: {error}")
    })?;
    Ok(())
}

pub(super) struct ReadyPublicationContext {
    pub(super) job_store: DownloadJobStore,
    pub(super) discovery_refresh: Arc<dyn DownloadPublicationRefresh>,
    pub(super) attribution_log: DaemonPerformanceAttributionLog,
    pub(super) validated_publications: Arc<Mutex<BTreeMap<String, String>>>,
    pub(super) model_folder_trash: Arc<dyn ModelFolderTrash>,
    pub(super) worker_control: Option<WorkerHandle>,
    pub(super) model_update_store: Option<ModelUpdateStore>,
    pub(super) catalog_revision: Option<String>,
    pub(super) progress_snapshot: DownloadProgressSnapshot,
}

pub(super) async fn publish_ready_download(
    huggingface_id: &str,
    revision: &str,
    publishing_job: DownloadJob,
    publication_context: ReadyPublicationContext,
) -> Result<(), String> {
    if publishing_job.replace_existing() {
        unload_idle_target_model_before_replace(
            publication_context.worker_control.as_ref(),
            huggingface_id,
        )
        .await?;
    }
    let trash_for_publish = publishing_job
        .replace_existing()
        .then_some(publication_context.model_folder_trash);
    let discovery_refresh = Arc::new(ProgressPublishingRefresh {
        discovery_refresh: publication_context.discovery_refresh,
        progress_snapshot: publication_context.progress_snapshot,
        publishing_job,
    });
    DownloadPublication::new(
        publication_context.job_store,
        publication_context.attribution_log,
    )
    .publish_with_trash(discovery_refresh, trash_for_publish)
    .await
    .map_err(|publication_error| publication_error.to_string())?;
    publication_context
        .validated_publications
        .lock()
        .await
        .insert(huggingface_id.to_owned(), revision.to_owned());
    if let Some(update_store) = publication_context.model_update_store {
        update_store.clear_after_publication(
            huggingface_id,
            revision,
            publication_context.catalog_revision.as_deref(),
        );
    }
    Ok(())
}

/// Adopts an existing managed model folder whose files already match every
/// size and cryptographic digest in the prepared manifest before any HTTP
/// payload transfer begins.
pub(super) async fn try_adopt_matching_published_directory_before_transfer(
    catalog_entry: &DownloadCatalogEntry,
    job_store: DownloadJobStore,
    discovery_refresh: Arc<dyn DownloadPublicationRefresh>,
    validated_publications: &Arc<Mutex<BTreeMap<String, String>>>,
    model_update_store: Option<&ModelUpdateStore>,
    catalog_revision: Option<&str>,
    progress_snapshot: &DownloadProgressSnapshot,
) -> Result<bool, String> {
    let adopted_directory = tokio::task::spawn_blocking(move || {
        job_store.try_adopt_matching_published_directory(discovery_refresh.as_ref())
    })
    .await
    .map_err(|join_error| join_error.to_string())?
    .map_err(|store_error| store_error.to_string())?;
    let Some(_) = adopted_directory else {
        return Ok(false);
    };
    progress_snapshot.clear();
    validated_publications.lock().await.insert(
        catalog_entry.huggingface_id().to_owned(),
        catalog_entry.revision().to_owned(),
    );
    if let Some(update_store) = model_update_store {
        update_store.clear_after_publication(
            catalog_entry.huggingface_id(),
            catalog_entry.revision(),
            catalog_revision,
        );
        update_store.clear_remote_revision(catalog_entry.huggingface_id());
    }
    tracing::info!(
        huggingface_id = catalog_entry.huggingface_id(),
        revision = catalog_entry.revision(),
        "adopted existing managed model folder matching manifest before payload transfer"
    );
    Ok(true)
}
