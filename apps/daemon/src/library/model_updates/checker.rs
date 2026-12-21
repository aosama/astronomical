//! Background and on-demand Hugging Face revision checks for installed
//! catalog models, verified with executable preflight before advertising an
//! update.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use config::DiscoveredModel;
use tokio::sync::{Notify, watch};

use super::managed_adoption::{
    UnprovenancedAdoptionRequest, UnprovenancedReconciliation, reconcile_unprovenanced_managed_copy,
};
use super::store::{
    ModelUpdateStore, VerifiedRemoteRevision, current_unix_millis, find_active_installed_copy,
    is_inside_managed_models_directory,
};
use crate::ResolvedRuntimeConfig;
use crate::library::catalog::catalog_copy_match::find_exact_copy;
use crate::library::{
    DownloadCatalog, DownloadCatalogEntry, DownloadExecutablePreflight, DownloadPublicationRefresh,
    HubManifestFile, HuggingFaceHub, HuggingFaceManifest, is_valid_immutable_revision,
};

/// Delay after daemon startup before the first background Hugging Face check,
/// matching the app update notice and skill update rhythm so boot and network
/// initialization settle first.
const INITIAL_UPDATE_CHECK_DELAY: Duration = Duration::from_secs(30);
/// Daily cadence between background Hugging Face model update checks.
const PERIODIC_UPDATE_CHECK_INTERVAL: Duration = Duration::from_secs(86_400);

/// Summary of one Hugging Face check pass across installed catalog models.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ModelUpdateCheckSummary {
    pub checked_model_count: usize,
    pub verified_update_count: usize,
    pub failed_model_count: usize,
}

/// Live dependencies for the background Hugging Face model update loop.
pub struct ModelUpdateCheckTarget {
    pub download_catalog: Arc<DownloadCatalog>,
    pub reloadable_config: Arc<RwLock<ResolvedRuntimeConfig>>,
    pub managed_models_directory: Option<PathBuf>,
    pub discovery_refresh: Option<Arc<dyn DownloadPublicationRefresh>>,
    pub hub: HuggingFaceHub,
    pub update_store: ModelUpdateStore,
    pub wakeup_notify: Arc<Notify>,
    pub shutdown_receiver: watch::Receiver<bool>,
}

/// Runs beside serving until daemon shutdown, periodically checking Hugging Face
/// for verified newer revisions of installed catalog models.
pub async fn keep_model_updates_checked(target: ModelUpdateCheckTarget) {
    run_model_update_check_loop(
        target,
        INITIAL_UPDATE_CHECK_DELAY,
        PERIODIC_UPDATE_CHECK_INTERVAL,
    )
    .await;
}

pub(super) async fn run_model_update_check_loop(
    mut target: ModelUpdateCheckTarget,
    initial_delay: Duration,
    check_interval: Duration,
) {
    if !wait_or_shutdown(
        &target.wakeup_notify,
        &mut target.shutdown_receiver,
        initial_delay,
    )
    .await
    {
        return;
    }
    loop {
        if *target.shutdown_receiver.borrow() {
            return;
        }
        let discovered_models = target
            .reloadable_config
            .read()
            .ok()
            .map(|config| config.discovered_models.clone())
            .unwrap_or_default();
        let summary = check_installed_catalog_models_for_updates_with_adoption(
            &target.download_catalog,
            &discovered_models,
            target.managed_models_directory.as_deref(),
            target.discovery_refresh.as_ref(),
            &target.hub,
            &target.update_store,
            current_unix_millis(),
        )
        .await;
        tracing::info!(
            checked_model_count = summary.checked_model_count,
            verified_update_count = summary.verified_update_count,
            failed_model_count = summary.failed_model_count,
            "completed Hugging Face model update check"
        );
        if !wait_or_shutdown(
            &target.wakeup_notify,
            &mut target.shutdown_receiver,
            check_interval,
        )
        .await
        {
            return;
        }
    }
}

/// Checks every installed catalog model against Hugging Face's default branch
/// and validates any newer commit with `DownloadExecutablePreflight` before
/// recording it as an available update.
pub async fn check_installed_catalog_models_for_updates(
    download_catalog: &DownloadCatalog,
    discovered_models: &[DiscoveredModel],
    hub: &HuggingFaceHub,
    update_store: &ModelUpdateStore,
    checked_at_unix_millis: u64,
) -> ModelUpdateCheckSummary {
    check_installed_catalog_models_for_updates_with_adoption(
        download_catalog,
        discovered_models,
        None,
        None,
        hub,
        update_store,
        checked_at_unix_millis,
    )
    .await
}

/// Checks every installed catalog model against Hugging Face's default branch
/// and reconciles any unprovenanced copies inside `managed_models_directory`
/// against their target manifest (adopting exact matches and flagging verified
/// runtime mismatches).
pub async fn check_installed_catalog_models_for_updates_with_adoption(
    download_catalog: &DownloadCatalog,
    discovered_models: &[DiscoveredModel],
    managed_models_directory: Option<&Path>,
    discovery_refresh: Option<&Arc<dyn DownloadPublicationRefresh>>,
    hub: &HuggingFaceHub,
    update_store: &ModelUpdateStore,
    checked_at_unix_millis: u64,
) -> ModelUpdateCheckSummary {
    let mut summary = ModelUpdateCheckSummary::default();
    let mut checked_ids = BTreeSet::new();
    let check_context = ModelUpdateCheckContext {
        discovered_models,
        managed_models_directory,
        discovery_refresh,
        hub,
        update_store,
        checked_at_unix_millis,
    };
    for catalog_entry in download_catalog.entries() {
        let huggingface_id = catalog_entry.huggingface_id();
        if !checked_ids.insert(huggingface_id.to_owned()) {
            continue;
        }
        let catalog_entry_names = catalog_entry.huggingface_ids().collect::<Vec<_>>();
        let Some(installed_copy) = find_active_installed_copy(
            &catalog_entry_names,
            catalog_entry.revision(),
            discovered_models,
            managed_models_directory,
            huggingface_id,
        ) else {
            continue;
        };
        summary.checked_model_count = summary.checked_model_count.saturating_add(1);
        check_single_installed_model(
            catalog_entry,
            &catalog_entry_names,
            installed_copy,
            &check_context,
            &mut summary,
        )
        .await;
    }
    update_store.record_check_completed(checked_at_unix_millis);
    summary
}

struct ModelUpdateCheckContext<'a> {
    discovered_models: &'a [DiscoveredModel],
    managed_models_directory: Option<&'a Path>,
    discovery_refresh: Option<&'a Arc<dyn DownloadPublicationRefresh>>,
    hub: &'a HuggingFaceHub,
    update_store: &'a ModelUpdateStore,
    checked_at_unix_millis: u64,
}

struct RemoteCheckOutcome {
    target_revision: String,
    prefetched_manifest: Option<HuggingFaceManifest>,
    recorded_remote_update: bool,
}

async fn check_single_installed_model(
    catalog_entry: &DownloadCatalogEntry,
    catalog_entry_names: &[&str],
    installed_copy: &DiscoveredModel,
    context: &ModelUpdateCheckContext<'_>,
    summary: &mut ModelUpdateCheckSummary,
) {
    let huggingface_id = catalog_entry.huggingface_id();
    let remote_outcome = evaluate_remote_revision(
        catalog_entry,
        catalog_entry_names,
        installed_copy,
        context,
        summary,
    )
    .await;
    let Some(managed_models_directory) = context.managed_models_directory else {
        return;
    };
    let is_unprovenanced_managed = !is_valid_immutable_revision(&installed_copy.revision)
        && is_inside_managed_models_directory(
            &installed_copy.model_directory,
            Some(managed_models_directory),
            huggingface_id,
        );
    if !is_unprovenanced_managed {
        return;
    }
    let Some(remote_outcome) = remote_outcome else {
        return;
    };
    let reconciliation = reconcile_unprovenanced_managed_copy(UnprovenancedAdoptionRequest {
        catalog_entry,
        managed_models_directory,
        installed_directory: &installed_copy.model_directory,
        target_revision: &remote_outcome.target_revision,
        prefetched_manifest: remote_outcome.prefetched_manifest.as_ref(),
        hub: context.hub,
        discovery_refresh: context.discovery_refresh,
        update_store: context.update_store,
    })
    .await;
    if remote_outcome.recorded_remote_update
        && matches!(
            reconciliation,
            UnprovenancedReconciliation::Adopted | UnprovenancedReconciliation::RuntimeUpToDate
        )
    {
        summary.verified_update_count = summary.verified_update_count.saturating_sub(1);
    }
}

async fn evaluate_remote_revision(
    catalog_entry: &DownloadCatalogEntry,
    catalog_entry_names: &[&str],
    installed_copy: &DiscoveredModel,
    context: &ModelUpdateCheckContext<'_>,
    summary: &mut ModelUpdateCheckSummary,
) -> Option<RemoteCheckOutcome> {
    let huggingface_id = catalog_entry.huggingface_id();
    let latest_revision = match context.hub.fetch_latest_revision(huggingface_id).await {
        Ok(latest) => latest,
        Err(hub_error) => {
            summary.failed_model_count = summary.failed_model_count.saturating_add(1);
            tracing::debug!(
                huggingface_id,
                error = %hub_error,
                "could not resolve latest Hugging Face revision for installed model"
            );
            return None;
        }
    };
    if latest_revision.revision() == catalog_entry.revision() {
        context.update_store.clear_remote_revision(huggingface_id);
        return Some(catalog_remote_outcome(catalog_entry));
    }
    if is_revision_already_installed(
        catalog_entry_names,
        latest_revision.revision(),
        installed_copy,
        context.discovered_models,
    ) {
        context.update_store.clear_remote_revision(huggingface_id);
        context.update_store.record_installed_remote_revision(
            huggingface_id,
            latest_revision.revision(),
            catalog_entry.revision(),
        );
        return None;
    }
    Some(
        verify_and_record_newer_remote_revision(
            catalog_entry,
            installed_copy,
            &latest_revision,
            context,
            summary,
        )
        .await,
    )
}

fn is_revision_already_installed(
    catalog_entry_names: &[&str],
    latest_revision: &str,
    installed_copy: &DiscoveredModel,
    discovered_models: &[DiscoveredModel],
) -> bool {
    latest_revision == installed_copy.revision
        || find_exact_copy(catalog_entry_names, latest_revision, discovered_models).is_some()
}

fn catalog_remote_outcome(catalog_entry: &DownloadCatalogEntry) -> RemoteCheckOutcome {
    RemoteCheckOutcome {
        target_revision: catalog_entry.revision().to_owned(),
        prefetched_manifest: None,
        recorded_remote_update: false,
    }
}

async fn verify_and_record_newer_remote_revision(
    catalog_entry: &DownloadCatalogEntry,
    installed_copy: &DiscoveredModel,
    latest_revision: &crate::library::HubLatestModelRevision,
    context: &ModelUpdateCheckContext<'_>,
    summary: &mut ModelUpdateCheckSummary,
) -> RemoteCheckOutcome {
    let huggingface_id = catalog_entry.huggingface_id();
    let baseline_revision = if is_valid_immutable_revision(&installed_copy.revision) {
        installed_copy.revision.as_str()
    } else {
        catalog_entry.revision()
    };
    match verify_remote_revision_if_runtime_changed(
        catalog_entry,
        baseline_revision,
        latest_revision.revision(),
        context.hub,
    )
    .await
    {
        Ok(Some(latest_manifest)) => {
            context.update_store.record_verified_remote_revision(
                huggingface_id,
                VerifiedRemoteRevision {
                    revision: latest_revision.revision().to_owned(),
                    total_bytes: latest_manifest.total_bytes(),
                    last_modified: latest_revision.last_modified().map(str::to_owned),
                    checked_at_unix_millis: context.checked_at_unix_millis,
                },
            );
            summary.verified_update_count = summary.verified_update_count.saturating_add(1);
            RemoteCheckOutcome {
                target_revision: latest_revision.revision().to_owned(),
                prefetched_manifest: Some(latest_manifest),
                recorded_remote_update: true,
            }
        }
        Ok(None) => {
            // Only non-runtime repo files (such as README.md or model-card screenshots)
            // changed between the baseline commit and Hugging Face's default branch.
            context.update_store.clear_remote_revision(huggingface_id);
            catalog_remote_outcome(catalog_entry)
        }
        Err(verification_reason) => {
            summary.failed_model_count = summary.failed_model_count.saturating_add(1);
            tracing::warn!(
                huggingface_id,
                revision = latest_revision.revision(),
                reason = %verification_reason,
                "ignoring newer Hugging Face revision that failed executable preflight"
            );
            catalog_remote_outcome(catalog_entry)
        }
    }
}

/// Fetches the newer revision's selected manifest, verifies that at least one
/// non-documentation runtime file actually differs from the baseline commit
/// (so README/screenshot edits never trigger multi-gigabyte re-downloads), and
/// runs executable preflight on the newer manifest.
async fn verify_remote_revision_if_runtime_changed(
    catalog_entry: &DownloadCatalogEntry,
    baseline_revision: &str,
    latest_revision: &str,
    hub: &HuggingFaceHub,
) -> Result<Option<HuggingFaceManifest>, String> {
    let latest_manifest = hub
        .fetch_selected_manifest(
            catalog_entry.huggingface_id(),
            latest_revision,
            catalog_entry.download_path_selection(),
        )
        .await
        .map_err(|error| error.to_string())?;
    if is_valid_immutable_revision(baseline_revision)
        && let Ok(baseline_manifest) = hub
            .fetch_selected_manifest(
                catalog_entry.huggingface_id(),
                baseline_revision,
                catalog_entry.download_path_selection(),
            )
            .await
        && runtime_payload_files_equal(&baseline_manifest, &latest_manifest)
    {
        return Ok(None);
    }
    DownloadExecutablePreflight::new(hub.clone())
        .validate(&latest_manifest)
        .await
        .map_err(|error| error.to_string())?;
    Ok(Some(latest_manifest))
}

fn runtime_payload_files_equal(
    installed_manifest: &HuggingFaceManifest,
    latest_manifest: &HuggingFaceManifest,
) -> bool {
    let installed_runtime_files: Vec<&HubManifestFile> = installed_manifest
        .files()
        .iter()
        .filter(|file| !is_documentation_only_path(file.relative_path()))
        .collect();
    let latest_runtime_files: Vec<&HubManifestFile> = latest_manifest
        .files()
        .iter()
        .filter(|file| !is_documentation_only_path(file.relative_path()))
        .collect();
    !installed_runtime_files.is_empty() && installed_runtime_files == latest_runtime_files
}

pub(super) fn is_documentation_only_path(relative_path: &str) -> bool {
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

async fn wait_or_shutdown(
    wakeup_notify: &Notify,
    shutdown_receiver: &mut watch::Receiver<bool>,
    duration: Duration,
) -> bool {
    if *shutdown_receiver.borrow() {
        return false;
    }
    tokio::select! {
        () = wakeup_notify.notified() => !*shutdown_receiver.borrow(),
        () = tokio::time::sleep(duration) => !*shutdown_receiver.borrow(),
        changed = shutdown_receiver.changed() => changed.is_ok() && !*shutdown_receiver.borrow(),
    }
}

#[cfg(test)]
#[path = "checker_tests.rs"]
mod tests;
