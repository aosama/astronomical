//! Shared model-update registry joining bundled catalog pins, verified remote
//! Hugging Face revisions, local model installations, and temporary "Not now"
//! reminder deferrals.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use config::DiscoveredModel;
use serde::Serialize;

use super::reminder_store::{
    DeferredModelUpdateRecord, MODEL_UPDATE_REMINDER_COOLDOWN_MILLIS, ModelUpdateReminderStore,
    SupersededCatalogRecord,
};
use crate::library::catalog::catalog_copy_match::{find_discovered_copy, find_exact_copy};
use crate::library::{
    DownloadCatalog, DownloadCatalogEntry, DownloadJob, is_valid_immutable_revision,
};

/// Verified remote commit discovered on Hugging Face for one catalog model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifiedRemoteRevision {
    pub revision: String,
    pub total_bytes: u64,
    pub last_modified: Option<String>,
    pub checked_at_unix_millis: u64,
}

/// Where the newer revision was discovered: pinned in Astronomical's bundled
/// release catalog or resolved live from Hugging Face's default branch.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelUpdateSource {
    Catalog,
    HuggingFace,
}

/// One installed catalog model that has a verified newer revision available.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct AvailableModelUpdate {
    pub huggingface_id: String,
    pub model_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub installed_revision: Option<String>,
    pub available_revision: String,
    pub source: ModelUpdateSource,
    pub approximate_size_bytes: u64,
    /// True when the active copy sits inside this instance's managed models
    /// folder so the older folder moves safely to Trash upon verification;
    /// false when Astronomical will download the newer verified revision into
    /// its managed models folder while leaving an external copy untouched.
    pub replaces_existing_in_place: bool,
    pub destination_directory: String,
    /// Present only while a temporary "Not now" reminder cooldown is active.
    /// Once this timestamp passes, automatic update prompts ask again.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reminder_deferred_until_unix_millis: Option<u64>,
    pub download_state: Option<&'static str>,
}

/// Compact summary projected onto `GET /v1/status` so the Menu Bar, Chat app,
/// and Observatory learn about pending updates through the existing status poll.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct StatusModelUpdateSummary {
    pub huggingface_id: String,
    pub model_id: String,
    pub available_revision: String,
    pub source: ModelUpdateSource,
    pub approximate_size_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reminder_deferred_until_unix_millis: Option<u64>,
}

#[derive(Debug, Default)]
struct ModelUpdateMemoryState {
    remote_revisions: BTreeMap<String, VerifiedRemoteRevision>,
    deferred_reminders: BTreeMap<String, DeferredModelUpdateRecord>,
    superseded_catalog: BTreeMap<String, SupersededCatalogRecord>,
    /// Unprovenanced folders inside the managed models directory whose files
    /// were verified against the target Hugging Face manifest and found stale.
    unprovenanced_managed_mismatches: BTreeMap<String, String>,
    last_checked_at_unix_millis: Option<u64>,
}

/// Thread-safe owner of verified Hugging Face update checks and temporary
/// "Not now" reminder deferrals.
#[derive(Clone)]
pub struct ModelUpdateStore {
    memory_state: Arc<RwLock<ModelUpdateMemoryState>>,
    reminder_store: Option<ModelUpdateReminderStore>,
}

impl Default for ModelUpdateStore {
    fn default() -> Self {
        Self::in_memory()
    }
}

impl ModelUpdateStore {
    #[must_use]
    pub fn in_memory() -> Self {
        Self {
            memory_state: Arc::new(RwLock::new(ModelUpdateMemoryState::default())),
            reminder_store: None,
        }
    }

    #[must_use]
    pub fn in_state_directory(state_directory: &Path) -> Self {
        let reminder_store = ModelUpdateReminderStore::in_state_directory(state_directory);
        let loaded_state = reminder_store.load_state();
        Self {
            memory_state: Arc::new(RwLock::new(ModelUpdateMemoryState {
                deferred_reminders: loaded_state.deferred,
                superseded_catalog: loaded_state.superseded_catalog,
                ..ModelUpdateMemoryState::default()
            })),
            reminder_store: Some(reminder_store),
        }
    }

    pub fn record_verified_remote_revision(
        &self,
        huggingface_id: &str,
        remote_revision: VerifiedRemoteRevision,
    ) {
        let mut state = self
            .memory_state
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state
            .remote_revisions
            .insert(huggingface_id.to_owned(), remote_revision);
    }

    pub fn clear_remote_revision(&self, huggingface_id: &str) {
        let mut state = self
            .memory_state
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.remote_revisions.remove(huggingface_id);
    }

    pub fn record_check_completed(&self, checked_at_unix_millis: u64) {
        let mut state = self
            .memory_state
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.last_checked_at_unix_millis = Some(checked_at_unix_millis);
    }

    #[must_use]
    pub fn last_checked_at_unix_millis(&self) -> Option<u64> {
        self.memory_state
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .last_checked_at_unix_millis
    }

    /// Defers automatic prompts for `(huggingface_id, revision)` after the user
    /// clicks "Not now", returning the timestamp when Astronomical will ask again.
    pub fn defer_revision_at(
        &self,
        huggingface_id: &str,
        revision: &str,
        now_unix_millis: u64,
    ) -> std::io::Result<u64> {
        if !is_valid_immutable_revision(revision) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid immutable revision",
            ));
        }
        let remind_after_unix_millis =
            now_unix_millis.saturating_add(MODEL_UPDATE_REMINDER_COOLDOWN_MILLIS);
        if let Some(reminder_store) = &self.reminder_store {
            reminder_store.defer(huggingface_id, revision, remind_after_unix_millis)?;
        }
        let mut state = self
            .memory_state
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.deferred_reminders.insert(
            huggingface_id.to_owned(),
            DeferredModelUpdateRecord {
                revision: revision.to_owned(),
                remind_after_unix_millis,
            },
        );
        Ok(remind_after_unix_millis)
    }

    pub fn clear_deferral(&self, huggingface_id: &str) {
        if let Some(reminder_store) = &self.reminder_store {
            let _ = reminder_store.clear(huggingface_id);
        }
        let mut state = self
            .memory_state
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.deferred_reminders.remove(huggingface_id);
    }

    pub fn record_unprovenanced_managed_mismatch(
        &self,
        huggingface_id: &str,
        target_revision: &str,
    ) {
        if !is_valid_immutable_revision(target_revision) {
            return;
        }
        let mut state = self
            .memory_state
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state
            .unprovenanced_managed_mismatches
            .insert(huggingface_id.to_owned(), target_revision.to_owned());
    }

    pub fn clear_unprovenanced_managed_mismatch(&self, huggingface_id: &str) {
        let mut state = self
            .memory_state
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state
            .unprovenanced_managed_mismatches
            .remove(huggingface_id);
    }

    /// Persists that `installed_revision` supersedes `catalog_revision` so
    /// restarting after a Hugging Face update never offers to downgrade back
    /// to an older catalog pin.
    pub fn record_installed_remote_revision(
        &self,
        huggingface_id: &str,
        installed_revision: &str,
        catalog_revision: &str,
    ) {
        if !is_valid_immutable_revision(installed_revision)
            || !is_valid_immutable_revision(catalog_revision)
        {
            return;
        }
        if let Some(reminder_store) = &self.reminder_store {
            let _ = reminder_store.record_superseded_catalog(
                huggingface_id,
                installed_revision,
                catalog_revision,
            );
        }
        let mut state = self
            .memory_state
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if installed_revision == catalog_revision {
            state.superseded_catalog.remove(huggingface_id);
        } else {
            state.superseded_catalog.insert(
                huggingface_id.to_owned(),
                SupersededCatalogRecord {
                    installed_revision: installed_revision.to_owned(),
                    superseded_catalog_revision: catalog_revision.to_owned(),
                },
            );
        }
    }

    /// Cleans up temporary update state once `published_revision` is installed
    /// or adopted, and records catalog supersession when the published commit
    /// came from Hugging Face ahead of the bundled catalog pin.
    pub fn clear_after_publication(
        &self,
        huggingface_id: &str,
        published_revision: &str,
        catalog_revision: Option<&str>,
    ) {
        self.clear_deferral(huggingface_id);
        self.clear_unprovenanced_managed_mismatch(huggingface_id);
        if let Some(catalog_revision) = catalog_revision {
            self.record_installed_remote_revision(
                huggingface_id,
                published_revision,
                catalog_revision,
            );
        }
    }

    /// Computes every installed catalog model whose active on-disk copy is
    /// behind the catalog's pinned revision or a verified newer Hugging Face revision.
    #[must_use]
    pub fn available_updates(
        &self,
        download_catalog: &DownloadCatalog,
        discovered_models: &[DiscoveredModel],
        validated_publications: &BTreeMap<String, String>,
        managed_models_directory: Option<&Path>,
        current_job: Option<&DownloadJob>,
    ) -> Vec<AvailableModelUpdate> {
        self.available_updates_at(
            download_catalog,
            discovered_models,
            validated_publications,
            managed_models_directory,
            current_job,
            current_unix_millis(),
        )
    }

    #[must_use]
    pub fn available_updates_at(
        &self,
        download_catalog: &DownloadCatalog,
        discovered_models: &[DiscoveredModel],
        validated_publications: &BTreeMap<String, String>,
        managed_models_directory: Option<&Path>,
        current_job: Option<&DownloadJob>,
        now_unix_millis: u64,
    ) -> Vec<AvailableModelUpdate> {
        let state = self
            .memory_state
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut updates = Vec::new();
        for catalog_entry in download_catalog.entries() {
            if let Some(update) = project_model_update(
                catalog_entry,
                discovered_models,
                validated_publications,
                managed_models_directory,
                current_job,
                &state,
                now_unix_millis,
            ) {
                updates.push(update);
            }
        }
        updates
    }

    /// Resolves a user-approved update target into a concrete catalog entry
    /// pinned to `requested_revision`, refusing any revision that is neither
    /// the release catalog's pin nor a verified remote Hugging Face revision.
    #[must_use]
    pub fn resolve_approved_entry(
        &self,
        download_catalog: &DownloadCatalog,
        huggingface_id: &str,
        requested_revision: &str,
    ) -> Option<DownloadCatalogEntry> {
        if !is_valid_immutable_revision(requested_revision) {
            return None;
        }
        let catalog_entry = download_catalog
            .entries()
            .iter()
            .find(|entry| entry.huggingface_id() == huggingface_id)?;
        if catalog_entry.revision() == requested_revision {
            return Some(catalog_entry.clone());
        }
        let state = self
            .memory_state
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let verified_remote = state.remote_revisions.get(huggingface_id)?;
        if verified_remote.revision != requested_revision {
            return None;
        }
        catalog_entry
            .with_revision(verified_remote.revision.clone())
            .ok()
            .map(|entry| entry.with_approximate_size_bytes(verified_remote.total_bytes))
    }
}

fn project_model_update(
    catalog_entry: &DownloadCatalogEntry,
    discovered_models: &[DiscoveredModel],
    validated_publications: &BTreeMap<String, String>,
    managed_models_directory: Option<&Path>,
    current_job: Option<&DownloadJob>,
    state: &ModelUpdateMemoryState,
    now_unix_millis: u64,
) -> Option<AvailableModelUpdate> {
    let huggingface_id = catalog_entry.huggingface_id();
    let (available_revision, source, approximate_size_bytes) =
        target_revision_for_entry(catalog_entry, state);
    let catalog_entry_names = catalog_entry.huggingface_ids().collect::<Vec<_>>();
    // If any discovered copy already carries the target revision, the model is
    // up to date even when an older copy also exists in another configured folder.
    if find_exact_copy(&catalog_entry_names, available_revision, discovered_models).is_some()
        || validated_publications
            .get(huggingface_id)
            .map(String::as_str)
            == Some(available_revision)
    {
        return None;
    }
    let installed_copy = find_active_installed_copy(
        &catalog_entry_names,
        catalog_entry.revision(),
        discovered_models,
        managed_models_directory,
        huggingface_id,
    )?;
    if installed_copy.revision == available_revision {
        return None;
    }
    if source == ModelUpdateSource::Catalog
        && state
            .superseded_catalog
            .get(huggingface_id)
            .is_some_and(|record| {
                record.installed_revision == installed_copy.revision
                    && record.superseded_catalog_revision == catalog_entry.revision()
            })
    {
        return None;
    }

    let replaces_existing_in_place = is_inside_managed_models_directory(
        &installed_copy.model_directory,
        managed_models_directory,
        huggingface_id,
    );
    let installed_has_immutable_revision = is_valid_immutable_revision(&installed_copy.revision);
    // Copies without an immutable commit SHA (manual copies or external CLI
    // downloads) cannot be assumed outdated without comparing against the
    // target manifest: external folders stay untouched, and managed folders
    // only prompt once manifest verification proves a runtime file differs.
    if !installed_has_immutable_revision {
        let has_verified_managed_mismatch = replaces_existing_in_place
            && state
                .unprovenanced_managed_mismatches
                .get(huggingface_id)
                .map(String::as_str)
                == Some(available_revision);
        if !has_verified_managed_mismatch {
            return None;
        }
    }

    let reminder_deferred_until_unix_millis = state
        .deferred_reminders
        .get(huggingface_id)
        .filter(|record| {
            record.revision == available_revision
                && now_unix_millis < record.remind_after_unix_millis
        })
        .map(|record| record.remind_after_unix_millis);
    let download_state = current_job
        .filter(|job| job.huggingface_id() == huggingface_id)
        .map(|job| job.state().as_str());

    Some(AvailableModelUpdate {
        huggingface_id: huggingface_id.to_owned(),
        model_id: catalog_entry.model_id().to_owned(),
        installed_revision: installed_has_immutable_revision
            .then(|| installed_copy.revision.clone()),
        available_revision: available_revision.to_owned(),
        source,
        approximate_size_bytes,
        replaces_existing_in_place,
        destination_directory: installed_copy.model_directory.display().to_string(),
        reminder_deferred_until_unix_millis,
        download_state,
    })
}

pub(super) fn find_active_installed_copy<'a>(
    catalog_entry_names: &[&str],
    catalog_revision: &str,
    discovered_models: &'a [DiscoveredModel],
    managed_models_directory: Option<&Path>,
    huggingface_id: &str,
) -> Option<&'a DiscoveredModel> {
    if let Some(managed_copy) = discovered_models.iter().find(|discovered| {
        is_inside_managed_models_directory(
            &discovered.model_directory,
            managed_models_directory,
            huggingface_id,
        )
    }) {
        return Some(managed_copy);
    }
    find_discovered_copy(catalog_entry_names, catalog_revision, discovered_models)
}

fn target_revision_for_entry<'a>(
    catalog_entry: &'a DownloadCatalogEntry,
    state: &'a ModelUpdateMemoryState,
) -> (&'a str, ModelUpdateSource, u64) {
    if let Some(remote) = state.remote_revisions.get(catalog_entry.huggingface_id())
        && remote.revision != catalog_entry.revision()
    {
        return (
            remote.revision.as_str(),
            ModelUpdateSource::HuggingFace,
            remote.total_bytes,
        );
    }
    (
        catalog_entry.revision(),
        ModelUpdateSource::Catalog,
        catalog_entry.approximate_size_bytes(),
    )
}

/// True only when `installed_directory` is Astronomical's own destination path
/// (`<managed_models_directory>/<org>/<repo>`), so Trash-backed replacement
/// moves that managed folder while leaving any external/shared folder intact.
pub(crate) fn is_inside_managed_models_directory(
    installed_directory: &Path,
    managed_models_directory: Option<&Path>,
    huggingface_id: &str,
) -> bool {
    let Some(managed_models_directory) = managed_models_directory else {
        return false;
    };
    let expected_directory = managed_models_directory.join(huggingface_id);
    if installed_directory == expected_directory {
        return true;
    }
    match (
        std::fs::canonicalize(installed_directory),
        std::fs::canonicalize(&expected_directory),
    ) {
        (Ok(installed_canonical), Ok(expected_canonical)) => {
            installed_canonical == expected_canonical
        }
        _ => false,
    }
}

impl From<&AvailableModelUpdate> for StatusModelUpdateSummary {
    fn from(update: &AvailableModelUpdate) -> Self {
        Self {
            huggingface_id: update.huggingface_id.clone(),
            model_id: update.model_id.clone(),
            available_revision: update.available_revision.clone(),
            source: update.source,
            approximate_size_bytes: update.approximate_size_bytes,
            reminder_deferred_until_unix_millis: update.reminder_deferred_until_unix_millis,
        }
    }
}

pub(crate) fn current_unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or_default()
}

#[cfg(test)]
#[path = "store_tests.rs"]
mod tests;
