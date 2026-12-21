//! Locked publication transactions kept separate from ordinary durable-job persistence.

use std::{
    fs,
    path::{Path, PathBuf},
};

use super::{
    DownloadJob, DownloadJobState, DownloadJobStore, DownloadJobStoreError,
    filesystem::{
        ensure_descendant_directory_or_absent, metadata_without_symlink, remove_file_if_present,
        synchronize_directory,
    },
    lock::acquire_existing_store_transaction_lock,
};
use crate::library::DownloadPublicationRefresh;
use crate::library::download::publication::provenance::write_publication_provenance;
use crate::library::download::transfer::payload_verification::verify_download_job_at_directory;
use crate::library::download::transfer::staged_file::create_descendant_directories;
use crate::library::model_folder_trash::ModelFolderTrash;

impl DownloadJobStore {
    /// Persists publication intent after preparing new staging or digest-matching prior output.
    pub(crate) fn replace_current_for_publication(
        &self,
        replacement_job: &DownloadJob,
    ) -> Result<(), DownloadJobStoreError> {
        let _operation_guard = self.lock_operations()?;
        let _transaction_lock = acquire_existing_store_transaction_lock(&self.models_directory)?
            .ok_or(DownloadJobStoreError::JobNotFound)?;
        let current_job = self
            .load_unlocked()?
            .ok_or(DownloadJobStoreError::JobNotFound)?;
        validate_publication_replacement(&current_job, replacement_job)?;
        let published_directory = self.published_directory(replacement_job);
        ensure_descendant_directory_or_absent(&self.models_directory, &published_directory)?;
        let staging_directory = replacement_job.staging_directory(&self.models_directory);
        ensure_descendant_directory_or_absent(&self.models_directory, &staging_directory)?;
        if !metadata_without_symlink(&staging_directory)?.is_some_and(|metadata| metadata.is_dir())
        {
            return Err(DownloadJobStoreError::InconsistentPublicationState);
        }
        write_replacement_provenance(&staging_directory, &published_directory, replacement_job)?;
        self.save_unlocked(replacement_job)
    }

    /// Atomically publishes verified staging, moving an older copy in
    /// Astronomical's models directory to the Trash when `replace_existing` is
    /// set on the verified job.
    pub(crate) fn publish_current_job_with_trash(
        &self,
        discovery_refresh: &dyn DownloadPublicationRefresh,
        model_folder_trash: Option<&dyn ModelFolderTrash>,
    ) -> Result<PathBuf, DownloadJobStoreError> {
        let _operation_guard = self.lock_operations()?;
        let _transaction_lock = acquire_existing_store_transaction_lock(&self.models_directory)?
            .ok_or(DownloadJobStoreError::JobNotFound)?;
        let download_job = self
            .load_unlocked()?
            .ok_or(DownloadJobStoreError::JobNotFound)?;
        if download_job.state() != DownloadJobState::Publishing {
            return Err(DownloadJobStoreError::PublishingRecoveryRequired);
        }
        let staging_directory = download_job.staging_directory(&self.models_directory);
        ensure_descendant_directory_or_absent(&self.models_directory, &staging_directory)?;
        let published_directory = self.published_directory(&download_job);
        ensure_descendant_directory_or_absent(&self.models_directory, &published_directory)?;
        self.publish_staged_files(
            &staging_directory,
            &published_directory,
            &download_job,
            model_folder_trash,
        )?;
        discovery_refresh
            .refresh(&published_directory)
            .map_err(|source| DownloadJobStoreError::DiscoveryRefresh { source })?;
        remove_file_if_present(&self.job_file_path())?;
        synchronize_directory(&self.models_directory)?;
        Ok(published_directory)
    }

    /// Adopts an existing managed model folder whose files already match every
    /// expected size and cryptographic digest in the current job, avoiding a
    /// redundant multi-gigabyte transfer over the network.
    pub(crate) fn try_adopt_matching_published_directory(
        &self,
        discovery_refresh: &dyn DownloadPublicationRefresh,
    ) -> Result<Option<PathBuf>, DownloadJobStoreError> {
        let _operation_guard = self.lock_operations()?;
        let Some(_transaction_lock) =
            acquire_existing_store_transaction_lock(&self.models_directory)?
        else {
            return Ok(None);
        };
        let Some(download_job) = self.load_unlocked()? else {
            return Ok(None);
        };
        if !download_job.has_exact_manifest() {
            return Ok(None);
        }
        let published_directory = self.published_directory(&download_job);
        ensure_descendant_directory_or_absent(&self.models_directory, &published_directory)?;
        if !metadata_without_symlink(&published_directory)?
            .is_some_and(|metadata| metadata.is_dir())
        {
            return Ok(None);
        }
        if verify_download_job_at_directory(&published_directory, &download_job).is_err() {
            return Ok(None);
        }
        write_publication_provenance(
            &published_directory,
            download_job.huggingface_id(),
            download_job.revision(),
        )?;
        let staging_directory = download_job.staging_directory(&self.models_directory);
        let _ = self.remove_staging_directory_if_present(&staging_directory);
        discovery_refresh
            .refresh(&published_directory)
            .map_err(|source| DownloadJobStoreError::DiscoveryRefresh { source })?;
        remove_file_if_present(&self.job_file_path())?;
        synchronize_directory(&self.models_directory)?;
        Ok(Some(published_directory))
    }

    fn publish_staged_files(
        &self,
        staging_directory: &Path,
        published_directory: &Path,
        download_job: &DownloadJob,
        model_folder_trash: Option<&dyn ModelFolderTrash>,
    ) -> Result<(), DownloadJobStoreError> {
        match (
            metadata_without_symlink(staging_directory)?,
            metadata_without_symlink(published_directory)?,
        ) {
            (Some(staging), None) if staging.is_dir() => {
                self.move_staging_into_place(staging_directory, published_directory)
            }
            (None, Some(published)) if published.is_dir() => Ok(()),
            (Some(staging), Some(published)) if staging.is_dir() && published.is_dir() => self
                .adopt_or_replace_published_directory(
                    staging_directory,
                    published_directory,
                    download_job,
                    model_folder_trash,
                ),
            _ => Err(DownloadJobStoreError::InconsistentPublicationState),
        }
    }

    fn adopt_or_replace_published_directory(
        &self,
        staging_directory: &Path,
        published_directory: &Path,
        download_job: &DownloadJob,
        model_folder_trash: Option<&dyn ModelFolderTrash>,
    ) -> Result<(), DownloadJobStoreError> {
        if verify_download_job_at_directory(published_directory, download_job).is_ok() {
            write_publication_provenance(
                published_directory,
                download_job.huggingface_id(),
                download_job.revision(),
            )?;
            return self.remove_staging_directory_if_present(staging_directory);
        }
        if !download_job.replace_existing() {
            return Err(DownloadJobStoreError::PublishedModelAlreadyExists);
        }
        let trash = model_folder_trash.ok_or(DownloadJobStoreError::PublishedModelAlreadyExists)?;
        trash.move_to_trash(published_directory)?;
        self.move_staging_into_place(staging_directory, published_directory)
    }

    /// Renames verified staging into the published location, then removes the emptied staging
    /// organisation folder (and `.incomplete` when nothing else is staged), as cancel does, so a
    /// published model leaves no empty hidden folders behind.
    fn move_staging_into_place(
        &self,
        staging_directory: &Path,
        published_directory: &Path,
    ) -> Result<(), DownloadJobStoreError> {
        let organization_directory = published_directory
            .parent()
            .ok_or(DownloadJobStoreError::InconsistentPublicationState)?;
        create_descendant_directories(&self.models_directory, organization_directory)?;
        fs::rename(staging_directory, published_directory).map_err(|source| {
            DownloadJobStoreError::PublishModel {
                path: published_directory.to_path_buf(),
                source,
            }
        })?;
        synchronize_directory(organization_directory)?;
        self.synchronize_removed_staging_ancestors(staging_directory)?;
        synchronize_directory(&self.models_directory)
    }

    fn published_directory(&self, download_job: &DownloadJob) -> PathBuf {
        let mut identity_components = download_job.huggingface_id().split('/');
        let organization = identity_components.next().unwrap_or_default();
        let model_name = identity_components.next().unwrap_or_default();
        self.models_directory.join(organization).join(model_name)
    }
}

fn validate_publication_replacement(
    current_job: &DownloadJob,
    replacement_job: &DownloadJob,
) -> Result<(), DownloadJobStoreError> {
    if current_job.state() != DownloadJobState::Verifying
        || replacement_job.state() != DownloadJobState::Publishing
        || current_job.huggingface_id() != replacement_job.huggingface_id()
        || current_job.revision() != replacement_job.revision()
        || replacement_job.updated_at_unix_millis() < current_job.updated_at_unix_millis()
        || replacement_job.bytes_completed() != current_job.bytes_completed()
    {
        return Err(DownloadJobStoreError::InvalidJobReplacement);
    }
    Ok(())
}

fn write_replacement_provenance(
    staging_directory: &Path,
    published_directory: &Path,
    replacement_job: &DownloadJob,
) -> Result<(), DownloadJobStoreError> {
    match metadata_without_symlink(published_directory)? {
        Some(metadata)
            if metadata.is_dir()
                && verify_download_job_at_directory(published_directory, replacement_job)
                    .is_ok() =>
        {
            // Exact provider digests make adopting an interrupted prior publication safe;
            // names, sizes, or structural discovery alone are insufficient evidence.
            write_publication_provenance(
                published_directory,
                replacement_job.huggingface_id(),
                replacement_job.revision(),
            )
        }
        Some(metadata) if replacement_job.replace_existing() && metadata.is_dir() => {
            // Keep the existing model intact on disk while preparing provenance
            // inside staging; the old copy moves to the Trash only at the atomic
            // publish swap boundary.
            write_publication_provenance(
                staging_directory,
                replacement_job.huggingface_id(),
                replacement_job.revision(),
            )
        }
        Some(_) => Err(DownloadJobStoreError::PublishedModelAlreadyExists),
        None => write_publication_provenance(
            staging_directory,
            replacement_job.huggingface_id(),
            replacement_job.revision(),
        ),
    }
}
