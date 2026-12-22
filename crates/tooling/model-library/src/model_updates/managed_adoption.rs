//! Verifies unprovenanced model folders inside Astronomical's managed models
//! directory against Hugging Face manifests before advertising updates or
//! writing durable provenance.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::store::ModelUpdateStore;
use crate::download::job::store::filesystem::{
    ensure_descendant_directory_or_absent, metadata_without_symlink,
};
use crate::download::publication_provenance::write_publication_provenance;
use crate::download::transfer::payload_verification::{
    verify_file_at_directory, verify_file_metadata_at_directory,
};
use crate::{
    DownloadCatalogEntry, DownloadPublicationRefresh, HuggingFaceHub, HuggingFaceManifest,
};

/// Returns whether `relative_path` is documentation or model-card media rather
/// than runtime weights or configuration.
#[must_use]
pub fn is_documentation_only_path(relative_path: &str) -> bool {
    let lower = relative_path.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "readme.md"
            | ".gitattributes"
            | ".gitignore"
            | "license"
            | "license.txt"
            | "license.md"
            | "notice"
    ) {
        return true;
    }
    if lower.starts_with("assets/") || lower.starts_with("images/") || lower.starts_with("docs/") {
        return true;
    }
    [".md", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"]
        .iter()
        .any(|suffix| lower.ends_with(suffix))
}

/// Result of comparing an unprovenanced managed model folder against a target
/// immutable Hugging Face manifest.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ManagedDirectoryVerification {
    /// Every file in the manifest exists locally with exact byte length and digest.
    ExactManifestMatch,
    /// Every non-documentation runtime file matches byte length and digest; only
    /// documentation or model-card media files differ or are absent.
    RuntimeFilesMatch,
    /// At least one non-documentation runtime file is missing or has a different
    /// byte length or digest.
    RuntimeMismatch,
}

/// Outcome of reconciling an unprovenanced managed folder during update checks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnprovenancedReconciliation {
    /// Exact manifest matched and durable publication provenance was written.
    Adopted,
    /// Runtime payload matches the target revision; no update prompt needed.
    RuntimeUpToDate,
    /// Runtime payload differs from the target revision; mismatch recorded.
    MismatchVerified,
    /// Could not verify (for example a transient Hub fetch failure); left quiet.
    Unverified,
}

/// Inputs required to reconcile one unprovenanced copy sitting inside
/// Astronomical's managed models directory.
pub struct UnprovenancedAdoptionRequest<'a> {
    pub catalog_entry: &'a DownloadCatalogEntry,
    pub managed_models_directory: &'a Path,
    pub installed_directory: &'a Path,
    pub target_revision: &'a str,
    pub prefetched_manifest: Option<&'a HuggingFaceManifest>,
    pub hub: &'a HuggingFaceHub,
    pub discovery_refresh: Option<&'a Arc<dyn DownloadPublicationRefresh>>,
    pub update_store: &'a ModelUpdateStore,
}

/// Verifies `model_directory` against `manifest` using a fast two-pass check:
/// metadata and byte lengths of runtime files first, then cryptographic digests.
pub fn verify_managed_directory_against_manifest(
    model_directory: &Path,
    manifest: &HuggingFaceManifest,
) -> ManagedDirectoryVerification {
    let Ok(Some(directory_metadata)) = metadata_without_symlink(model_directory) else {
        return ManagedDirectoryVerification::RuntimeMismatch;
    };
    if !directory_metadata.is_dir() || !runtime_files_match_directory(model_directory, manifest) {
        return ManagedDirectoryVerification::RuntimeMismatch;
    }
    let documentation_files_match = manifest
        .files()
        .iter()
        .filter(|file| is_documentation_only_path(file.relative_path()))
        .all(|doc_file| {
            verify_file_at_directory(
                model_directory,
                doc_file.relative_path(),
                doc_file.expected_bytes(),
                doc_file.digest(),
            )
            .is_ok()
        });
    if documentation_files_match {
        ManagedDirectoryVerification::ExactManifestMatch
    } else {
        ManagedDirectoryVerification::RuntimeFilesMatch
    }
}

fn runtime_files_match_directory(model_directory: &Path, manifest: &HuggingFaceManifest) -> bool {
    let runtime_files: Vec<_> = manifest
        .files()
        .iter()
        .filter(|file| !is_documentation_only_path(file.relative_path()))
        .collect();
    if runtime_files.is_empty() {
        return false;
    }
    // Check cheap file metadata across every runtime file first so an outdated
    // multi-gigabyte model fails in milliseconds before reading weight shards.
    let all_sizes_match = runtime_files.iter().all(|runtime_file| {
        verify_file_metadata_at_directory(
            model_directory,
            runtime_file.relative_path(),
            runtime_file.expected_bytes(),
        )
        .is_ok()
    });
    all_sizes_match
        && runtime_files.iter().all(|runtime_file| {
            verify_file_at_directory(
                model_directory,
                runtime_file.relative_path(),
                runtime_file.expected_bytes(),
                runtime_file.digest(),
            )
            .is_ok()
        })
}

/// Fetches (or reuses) the target manifest, verifies the local folder on a
/// blocking thread, and either adopts provenance in place, suppresses doc-only
/// noise, or records a verified runtime mismatch.
pub async fn reconcile_unprovenanced_managed_copy(
    request: UnprovenancedAdoptionRequest<'_>,
) -> UnprovenancedReconciliation {
    let Some(target_manifest) = resolve_target_manifest(&request).await else {
        return UnprovenancedReconciliation::Unverified;
    };
    let verification =
        verify_directory_blocking(request.installed_directory.to_path_buf(), target_manifest).await;
    apply_verification_outcome(&request, verification).await
}

async fn resolve_target_manifest(
    request: &UnprovenancedAdoptionRequest<'_>,
) -> Option<HuggingFaceManifest> {
    if let Some(manifest) = request.prefetched_manifest
        && manifest.revision() == request.target_revision
    {
        return Some(manifest.clone());
    }
    match request
        .hub
        .fetch_selected_manifest(
            request.catalog_entry.huggingface_id(),
            request.target_revision,
            request.catalog_entry.download_path_selection(),
        )
        .await
    {
        Ok(manifest) => Some(manifest),
        Err(hub_error) => {
            tracing::debug!(
                huggingface_id = request.catalog_entry.huggingface_id(),
                revision = request.target_revision,
                error = %hub_error,
                "could not fetch manifest to verify unprovenanced managed model folder"
            );
            None
        }
    }
}

async fn verify_directory_blocking(
    installed_directory: PathBuf,
    manifest: HuggingFaceManifest,
) -> ManagedDirectoryVerification {
    tokio::task::spawn_blocking(move || {
        verify_managed_directory_against_manifest(&installed_directory, &manifest)
    })
    .await
    .unwrap_or(ManagedDirectoryVerification::RuntimeMismatch)
}

async fn apply_verification_outcome(
    request: &UnprovenancedAdoptionRequest<'_>,
    verification: ManagedDirectoryVerification,
) -> UnprovenancedReconciliation {
    let huggingface_id = request.catalog_entry.huggingface_id();
    let catalog_revision = request.catalog_entry.revision();
    match verification {
        ManagedDirectoryVerification::ExactManifestMatch => {
            if persist_adopted_provenance(request).await {
                request.update_store.clear_after_publication(
                    huggingface_id,
                    request.target_revision,
                    Some(catalog_revision),
                );
                request.update_store.clear_remote_revision(huggingface_id);
                tracing::info!(
                    huggingface_id,
                    revision = request.target_revision,
                    "adopted matching managed model folder by writing verified provenance"
                );
                UnprovenancedReconciliation::Adopted
            } else {
                request
                    .update_store
                    .clear_unprovenanced_managed_mismatch(huggingface_id);
                UnprovenancedReconciliation::RuntimeUpToDate
            }
        }
        ManagedDirectoryVerification::RuntimeFilesMatch => {
            request
                .update_store
                .clear_unprovenanced_managed_mismatch(huggingface_id);
            if request.target_revision != catalog_revision {
                request.update_store.clear_remote_revision(huggingface_id);
            }
            UnprovenancedReconciliation::RuntimeUpToDate
        }
        ManagedDirectoryVerification::RuntimeMismatch => {
            request
                .update_store
                .record_unprovenanced_managed_mismatch(huggingface_id, request.target_revision);
            UnprovenancedReconciliation::MismatchVerified
        }
    }
}

async fn persist_adopted_provenance(request: &UnprovenancedAdoptionRequest<'_>) -> bool {
    let managed_models_directory = request.managed_models_directory.to_path_buf();
    let installed_directory = request.installed_directory.to_path_buf();
    let huggingface_id = request.catalog_entry.huggingface_id().to_owned();
    let target_revision = request.target_revision.to_owned();
    let discovery_refresh = request.discovery_refresh.cloned();
    tokio::task::spawn_blocking(move || {
        ensure_descendant_directory_or_absent(&managed_models_directory, &installed_directory)?;
        write_publication_provenance(&installed_directory, &huggingface_id, &target_revision)?;
        if let Some(refresh) = discovery_refresh
            && let Err(refresh_error) = refresh.refresh(&installed_directory)
        {
            tracing::warn!(
                huggingface_id,
                error = %refresh_error,
                "adopted managed model provenance but discovery refresh failed"
            );
        }
        Ok::<(), crate::DownloadJobStoreError>(())
    })
    .await
    .is_ok_and(|result| result.is_ok())
}
