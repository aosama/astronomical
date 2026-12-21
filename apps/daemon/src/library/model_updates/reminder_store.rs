//! Persistent time-bounded "Not now" reminder deferrals for Hugging Face
//! model update prompts, stored atomically under the instance state directory.
//!
//! Users never permanently skip a model version: choosing "Not now" snoozes
//! automatic reminders for [`MODEL_UPDATE_REMINDER_COOLDOWN_MILLIS`] and then
//! prompts again until the model is updated or a newer commit supersedes it.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::library::{is_valid_huggingface_id, is_valid_immutable_revision};

/// How long clicking "Not now" quiets automatic model update prompts before
/// asking again (4 hours).
pub const MODEL_UPDATE_REMINDER_COOLDOWN_MILLIS: u64 = 4 * 60 * 60 * 1_000;

const REMINDER_FILE_NAME: &str = "deferred-model-updates.json";
const REMINDER_SCHEMA_VERSION: u32 = 1;
const MAXIMUM_REMINDER_FILE_BYTES: u64 = 256 * 1024;
static NEXT_REMINDER_TMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

/// One temporary reminder deferral for a specific repository commit.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct DeferredModelUpdateRecord {
    pub revision: String,
    pub remind_after_unix_millis: u64,
}

/// Records that an installed verified Hugging Face revision intentionally
/// supersedes an older pinned catalog revision, preventing downgrade prompts
/// across daemon restarts until the catalog moves to a different commit.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct SupersededCatalogRecord {
    pub installed_revision: String,
    pub superseded_catalog_revision: String,
}

/// Complete durable state persisted in `deferred-model-updates.json`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LoadedReminderState {
    pub deferred: BTreeMap<String, DeferredModelUpdateRecord>,
    pub superseded_catalog: BTreeMap<String, SupersededCatalogRecord>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct ReminderDocument {
    version: u32,
    deferred: BTreeMap<String, DeferredModelUpdateRecord>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    superseded_catalog: BTreeMap<String, SupersededCatalogRecord>,
}

/// Durable map from `huggingface_id` to its temporary "Not now" reminder
/// deadline. Once the deadline passes (or a newer commit is published), the
/// prompt asks again.
#[derive(Clone, Debug)]
pub struct ModelUpdateReminderStore {
    file_path: PathBuf,
}

impl ModelUpdateReminderStore {
    #[must_use]
    pub fn in_state_directory(state_directory: &Path) -> Self {
        Self {
            file_path: state_directory.join(REMINDER_FILE_NAME),
        }
    }

    #[must_use]
    pub fn load_state(&self) -> LoadedReminderState {
        let Ok(metadata) = fs::symlink_metadata(&self.file_path) else {
            return LoadedReminderState::default();
        };
        if !metadata.is_file() || metadata.len() > MAXIMUM_REMINDER_FILE_BYTES {
            return LoadedReminderState::default();
        }
        let Ok(bytes) = fs::read(&self.file_path) else {
            return LoadedReminderState::default();
        };
        let Ok(document) = serde_json::from_slice::<ReminderDocument>(&bytes) else {
            return LoadedReminderState::default();
        };
        if document.version != REMINDER_SCHEMA_VERSION {
            return LoadedReminderState::default();
        }
        let deferred = document
            .deferred
            .into_iter()
            .filter(|(huggingface_id, record)| {
                is_valid_huggingface_id(huggingface_id)
                    && is_valid_immutable_revision(&record.revision)
                    && record.remind_after_unix_millis > 0
            })
            .collect();
        let superseded_catalog = document
            .superseded_catalog
            .into_iter()
            .filter(|(huggingface_id, record)| {
                is_valid_huggingface_id(huggingface_id)
                    && is_valid_immutable_revision(&record.installed_revision)
                    && is_valid_immutable_revision(&record.superseded_catalog_revision)
                    && record.installed_revision != record.superseded_catalog_revision
            })
            .collect();
        LoadedReminderState {
            deferred,
            superseded_catalog,
        }
    }

    pub fn defer(
        &self,
        huggingface_id: &str,
        revision: &str,
        remind_after_unix_millis: u64,
    ) -> std::io::Result<()> {
        if !is_valid_huggingface_id(huggingface_id) || !is_valid_immutable_revision(revision) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "deferral requires a valid Hugging Face repository ID and immutable revision",
            ));
        }
        let mut state = self.load_state();
        state.deferred.insert(
            huggingface_id.to_owned(),
            DeferredModelUpdateRecord {
                revision: revision.to_owned(),
                remind_after_unix_millis,
            },
        );
        self.save_state(&state)
    }

    pub fn clear(&self, huggingface_id: &str) -> std::io::Result<()> {
        let mut state = self.load_state();
        if state.deferred.remove(huggingface_id).is_none() {
            return Ok(());
        }
        self.save_state(&state)
    }

    pub fn record_superseded_catalog(
        &self,
        huggingface_id: &str,
        installed_revision: &str,
        superseded_catalog_revision: &str,
    ) -> std::io::Result<()> {
        if !is_valid_huggingface_id(huggingface_id)
            || !is_valid_immutable_revision(installed_revision)
            || !is_valid_immutable_revision(superseded_catalog_revision)
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "superseded catalog record requires valid repository ID and immutable revisions",
            ));
        }
        let mut state = self.load_state();
        if installed_revision == superseded_catalog_revision {
            if state.superseded_catalog.remove(huggingface_id).is_none() {
                return Ok(());
            }
            return self.save_state(&state);
        }
        state.superseded_catalog.insert(
            huggingface_id.to_owned(),
            SupersededCatalogRecord {
                installed_revision: installed_revision.to_owned(),
                superseded_catalog_revision: superseded_catalog_revision.to_owned(),
            },
        );
        self.save_state(&state)
    }

    fn save_state(&self, state: &LoadedReminderState) -> std::io::Result<()> {
        let Some(parent_directory) = self.file_path.parent() else {
            return Err(std::io::Error::other(
                "reminder store path has no parent directory",
            ));
        };
        fs::create_dir_all(parent_directory)?;
        let document = ReminderDocument {
            version: REMINDER_SCHEMA_VERSION,
            deferred: state.deferred.clone(),
            superseded_catalog: state.superseded_catalog.clone(),
        };
        let serialized_bytes =
            serde_json::to_vec_pretty(&document).map_err(std::io::Error::other)?;
        let sequence = NEXT_REMINDER_TMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let temporary_path = parent_directory.join(format!(
            ".deferred-model-updates.tmp.{}.{}",
            std::process::id(),
            sequence
        ));
        let mut temporary_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&temporary_path)?;
        if let Err(write_error) = temporary_file
            .write_all(&serialized_bytes)
            .and_then(|()| temporary_file.sync_all())
        {
            let _ = fs::remove_file(&temporary_path);
            return Err(write_error);
        }
        if let Err(rename_error) = fs::rename(&temporary_path, &self.file_path) {
            let _ = fs::remove_file(&temporary_path);
            return Err(rename_error);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "reminder_store_tests.rs"]
mod tests;
