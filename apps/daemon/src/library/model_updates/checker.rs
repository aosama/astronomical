//! Background and on-demand Hugging Face revision checks for installed
//! catalog models, verified with executable preflight before advertising an
//! update.

use std::collections::BTreeSet;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use config::DiscoveredModel;
use tokio::sync::{Notify, watch};

use super::store::{ModelUpdateStore, VerifiedRemoteRevision, current_unix_millis};
use crate::ResolvedRuntimeConfig;
use crate::library::catalog::catalog_copy_match::{find_discovered_copy, find_exact_copy};
use crate::library::{
    DownloadCatalog, DownloadCatalogEntry, DownloadExecutablePreflight, HubManifestFile,
    HuggingFaceHub, HuggingFaceManifest, is_valid_immutable_revision,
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
        let summary = check_installed_catalog_models_for_updates(
            &target.download_catalog,
            &discovered_models,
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
    let mut summary = ModelUpdateCheckSummary::default();
    let mut checked_ids = BTreeSet::new();
    let check_context = ModelUpdateCheckContext {
        discovered_models,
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
        let Some(installed_copy) = find_discovered_copy(
            &catalog_entry_names,
            catalog_entry.revision(),
            discovered_models,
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
    hub: &'a HuggingFaceHub,
    update_store: &'a ModelUpdateStore,
    checked_at_unix_millis: u64,
}

async fn check_single_installed_model(
    catalog_entry: &DownloadCatalogEntry,
    catalog_entry_names: &[&str],
    installed_copy: &DiscoveredModel,
    context: &ModelUpdateCheckContext<'_>,
    summary: &mut ModelUpdateCheckSummary,
) {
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
            return;
        }
    };
    if latest_revision.revision() == catalog_entry.revision()
        || latest_revision.revision() == installed_copy.revision
        || find_exact_copy(
            catalog_entry_names,
            latest_revision.revision(),
            context.discovered_models,
        )
        .is_some()
    {
        context.update_store.clear_remote_revision(huggingface_id);
        return;
    }
    match verify_remote_revision_if_runtime_changed(
        catalog_entry,
        &installed_copy.revision,
        latest_revision.revision(),
        context.hub,
    )
    .await
    {
        Ok(Some(total_bytes)) => {
            context.update_store.record_verified_remote_revision(
                huggingface_id,
                VerifiedRemoteRevision {
                    revision: latest_revision.revision().to_owned(),
                    total_bytes,
                    last_modified: latest_revision.last_modified().map(str::to_owned),
                    checked_at_unix_millis: context.checked_at_unix_millis,
                },
            );
            summary.verified_update_count = summary.verified_update_count.saturating_add(1);
        }
        Ok(None) => {
            // Only non-runtime repo files (such as README.md or model-card screenshots)
            // changed between the installed commit and Hugging Face's default branch.
            context.update_store.clear_remote_revision(huggingface_id);
        }
        Err(verification_reason) => {
            summary.failed_model_count = summary.failed_model_count.saturating_add(1);
            tracing::warn!(
                huggingface_id,
                revision = latest_revision.revision(),
                reason = %verification_reason,
                "ignoring newer Hugging Face revision that failed executable preflight"
            );
        }
    }
}

/// Fetches the newer revision's selected manifest, verifies that at least one
/// non-documentation runtime file actually differs from the installed commit
/// (so README/screenshot edits never trigger multi-gigabyte re-downloads), and
/// runs executable preflight on the newer manifest.
async fn verify_remote_revision_if_runtime_changed(
    catalog_entry: &DownloadCatalogEntry,
    installed_revision: &str,
    latest_revision: &str,
    hub: &HuggingFaceHub,
) -> Result<Option<u64>, String> {
    let latest_manifest = hub
        .fetch_selected_manifest(
            catalog_entry.huggingface_id(),
            latest_revision,
            catalog_entry.download_path_selection(),
        )
        .await
        .map_err(|error| error.to_string())?;
    if is_valid_immutable_revision(installed_revision)
        && let Ok(installed_manifest) = hub
            .fetch_selected_manifest(
                catalog_entry.huggingface_id(),
                installed_revision,
                catalog_entry.download_path_selection(),
            )
            .await
        && runtime_payload_files_equal(&installed_manifest, &latest_manifest)
    {
        return Ok(None);
    }
    DownloadExecutablePreflight::new(hub.clone())
        .validate(&latest_manifest)
        .await
        .map_err(|error| error.to_string())?;
    Ok(Some(latest_manifest.total_bytes()))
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

fn is_documentation_only_path(relative_path: &str) -> bool {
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
