//! Background task execution for `LibraryDownloadCoordinator`: manifest and
//! disk preflight, resumable payload transfer, and atomic publication.

use std::path::Path;
use std::sync::Arc;

use crate::library::model_updates::store::current_unix_millis;
use crate::library::{
    DownloadCatalogEntry, DownloadDiskPreflight, DownloadExecutablePreflightError, DownloadJob,
    DownloadJobPublicErrorCode, DownloadJobStore, DownloadJobStoreError, DownloadManifestPreflight,
    DownloadManifestPreflightError, DownloadPayloadTransfer, DownloadPayloadTransferOutcome,
    DownloadProgressSnapshot, DownloadPublicationRefresh, DownloadTransferControl,
    HubPayloadTransport, HubTransport, HuggingFaceHub,
};

use super::approved_update_replacement::{self, ReadyPublicationContext, publish_ready_download};
use super::{LibraryDownloadCoordinator, LibraryDownloadCoordinatorError, SharedDiskCapacityQuery};

pub(super) struct ProgressPublishingRefresh {
    pub(super) discovery_refresh: Arc<dyn DownloadPublicationRefresh>,
    pub(super) progress_snapshot: DownloadProgressSnapshot,
    pub(super) publishing_job: DownloadJob,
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

impl LibraryDownloadCoordinator {
    fn ready_publication_context(&self, huggingface_id: &str) -> ReadyPublicationContext {
        let catalog_revision = self
            .download_catalog
            .entries()
            .iter()
            .find(|catalog_entry| catalog_entry.huggingface_id() == huggingface_id)
            .map(|catalog_entry| catalog_entry.revision().to_owned());
        ReadyPublicationContext {
            job_store: self.job_store.clone(),
            discovery_refresh: Arc::clone(&self.discovery_refresh),
            attribution_log: self.attribution_log.clone(),
            validated_publications: Arc::clone(&self.validated_publications),
            model_folder_trash: Arc::clone(&self.model_folder_trash),
            worker_control: self.worker_control.clone(),
            model_update_store: self.model_update_store.clone(),
            catalog_revision,
            progress_snapshot: self.progress_snapshot.clone(),
        }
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
        let task_dependencies = DownloadTaskDependencies {
            capacity_query: self.capacity_query.clone(),
            metadata_transport: Arc::clone(&self.metadata_transport),
            payload_transport: Arc::clone(&self.payload_transport),
            transfer_control,
            publication_context: self.ready_publication_context(catalog_entry.huggingface_id()),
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

    pub(super) async fn spawn_publication_task(
        &self,
    ) -> Result<(), LibraryDownloadCoordinatorError> {
        let publishing_job = self
            .current_job()
            .await?
            .ok_or(LibraryDownloadCoordinatorError::JobNotFound)?;
        let huggingface_id = publishing_job.huggingface_id().to_owned();
        let revision = publishing_job.revision().to_owned();
        *self.active_huggingface_id.lock().await = Some(huggingface_id.clone());
        let publication_context = self.ready_publication_context(&huggingface_id);
        let queue_wakeup = Arc::clone(&self.queue_wakeup);
        *self.active_task.lock().await = Some(tokio::spawn(async move {
            if let Err(publication_error) = publish_ready_download(
                &huggingface_id,
                &revision,
                publishing_job,
                publication_context,
            )
            .await
            {
                tracing::warn!(error = %publication_error, "Library publication recovery stopped");
            }
            queue_wakeup.notify_one();
        }));
        Ok(())
    }
}

struct DownloadTaskDependencies {
    capacity_query: SharedDiskCapacityQuery,
    metadata_transport: Arc<dyn HubTransport>,
    payload_transport: Arc<dyn HubPayloadTransport>,
    transfer_control: DownloadTransferControl,
    publication_context: ReadyPublicationContext,
}

async fn run_download(
    catalog_entry: DownloadCatalogEntry,
    replace_existing: bool,
    dependencies: DownloadTaskDependencies,
) -> Result<(), String> {
    let prepared_at_unix_millis = current_unix_millis();
    let publication_context = dependencies.publication_context;
    let preflight = DownloadManifestPreflight::new(
        publication_context.job_store.clone(),
        DownloadDiskPreflight::new(dependencies.capacity_query),
        HuggingFaceHub::new(dependencies.metadata_transport),
        publication_context.attribution_log.clone(),
    );
    if let Err(preflight_error) = preflight
        .prepare_with_replacement(
            &catalog_entry,
            prepared_at_unix_millis,
            prepared_at_unix_millis,
            prepared_at_unix_millis,
            replace_existing,
        )
        .await
    {
        persist_preflight_failure(
            &publication_context.job_store,
            preflight_public_error(&preflight_error),
        )
        .await;
        return Err(preflight_error.to_string());
    }
    if approved_update_replacement::try_adopt_matching_published_directory_before_transfer(
        &catalog_entry,
        publication_context.job_store.clone(),
        Arc::clone(&publication_context.discovery_refresh),
        &publication_context.validated_publications,
        publication_context.model_update_store.as_ref(),
        publication_context.catalog_revision.as_deref(),
        &publication_context.progress_snapshot,
    )
    .await?
    {
        return Ok(());
    }
    let transfer = DownloadPayloadTransfer::with_progress_snapshot(
        publication_context.job_store.clone(),
        dependencies.payload_transport,
        publication_context.attribution_log.clone(),
        dependencies.transfer_control,
        publication_context.progress_snapshot.clone(),
    );
    match transfer.resume(current_unix_millis()).await {
        Ok(DownloadPayloadTransferOutcome::Paused(_)) => Ok(()),
        Ok(DownloadPayloadTransferOutcome::ReadyToPublish(publishing_job)) => {
            publish_ready_download(
                catalog_entry.huggingface_id(),
                catalog_entry.revision(),
                publishing_job,
                publication_context,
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
    preflight_error_code: DownloadJobPublicErrorCode,
) {
    let job_store = job_store.clone();
    let failure_outcome = tokio::task::spawn_blocking(move || {
        let failed_at_unix_millis = current_unix_millis();
        let Some(mut failed_job) = job_store.pause_current_job(failed_at_unix_millis)? else {
            return Ok::<(), DownloadJobStoreError>(());
        };
        failed_job.mark_failed(preflight_error_code, failed_at_unix_millis)?;
        job_store.replace_current(&failed_job)
    })
    .await;
    if let Ok(Err(failure_error)) = failure_outcome {
        tracing::warn!(error = %failure_error, "Library failure state could not be persisted");
    }
}

#[cfg(test)]
#[path = "coordinator_tasks_tests.rs"]
mod coordinator_tasks_tests;
