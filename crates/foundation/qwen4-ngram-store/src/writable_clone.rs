//! Isolated writable Qwen4 checkpoint clone management inside Astronomical's state directory.
//!
//! Keeps installed Qwen4 model folders byte-for-byte untouched by materializing a
//! copy-on-write clone (APFS `cp -c` on macOS with automatic byte-copy fallback
//! elsewhere) under `<state_directory>/ngram_database/<model_slug>/checkpoint`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use lowercase_hex::encode_lowercase_hex;
use ngram_database_contract::NgramModelSlotSummary;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::catalog::NgramCatalogStore;
use crate::error::Qwen4NgramStoreError;

const NGRAM_DATABASE_SUBDIRECTORY: &str = "ngram_database";
const CHECKPOINT_FOLDER_NAME: &str = "checkpoint";
const CATALOG_FILE_NAME: &str = "catalog.json";
const MANIFEST_FILE_NAME: &str = "clone_manifest.json";

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct WritableCloneManifest {
    model_id: String,
    base_checkpoint_fingerprint: String,
}

/// Resolved filesystem layout for one Qwen4 model's isolated N-gram database slot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WritableCloneSlot {
    pub model_id: String,
    pub base_model_directory: PathBuf,
    pub slot_directory: PathBuf,
    pub checkpoint_directory: PathBuf,
    pub catalog_path: PathBuf,
    manifest_path: PathBuf,
}

impl WritableCloneSlot {
    /// Resolves the state-directory N-gram slot for `(model_id, base_model_directory)`.
    #[must_use]
    pub fn resolve(state_directory: &Path, model_id: &str, base_model_directory: &Path) -> Self {
        let slug = deterministic_model_slug(model_id);
        let slot_directory = state_directory.join(NGRAM_DATABASE_SUBDIRECTORY).join(slug);
        let checkpoint_directory = slot_directory.join(CHECKPOINT_FOLDER_NAME);
        let catalog_path = slot_directory.join(CATALOG_FILE_NAME);
        let manifest_path = slot_directory.join(MANIFEST_FILE_NAME);
        Self {
            model_id: model_id.to_owned(),
            base_model_directory: base_model_directory.to_path_buf(),
            slot_directory,
            checkpoint_directory,
            catalog_path,
            manifest_path,
        }
    }

    /// Returns true when the writable checkpoint clone has been materialized on disk.
    #[must_use]
    pub fn is_writable_clone_ready(&self) -> bool {
        self.checkpoint_directory.join("config.json").is_file()
    }

    /// Directory used for read-only inspection (`DESCRIBE`, `128-Shard Map`, `Inspect Row`):
    /// prefers the writable clone when materialized and otherwise reads the base checkpoint.
    #[must_use]
    pub fn active_inspection_directory(&self) -> &Path {
        if self.is_writable_clone_ready() {
            &self.checkpoint_directory
        } else {
            &self.base_model_directory
        }
    }

    /// Directory Astronomical's inference worker should load when serving `model_id`:
    /// routes to the writable clone whenever active compiled facts exist, and to the
    /// untouched base checkpoint when zero facts are active.
    #[must_use]
    pub fn effective_serving_directory(&self) -> PathBuf {
        if self.is_writable_clone_ready()
            && NgramCatalogStore::load_or_empty(&self.catalog_path)
                .is_ok_and(|catalog| !catalog.facts.is_empty())
        {
            self.checkpoint_directory.clone()
        } else {
            self.base_model_directory.clone()
        }
    }

    /// Summarizes the slot's writable clone readiness and active fact counts without GPU work.
    pub fn summarize(&self) -> Result<NgramModelSlotSummary, Qwen4NgramStoreError> {
        let catalog = NgramCatalogStore::load_or_empty(&self.catalog_path)?;
        let clone_ready = self.is_writable_clone_ready();
        let active_fact_count = catalog.facts.len();
        let modified_row_count = catalog.active_modified_row_ids().len();
        Ok(NgramModelSlotSummary {
            model_id: self.model_id.clone(),
            base_model_directory: self.base_model_directory.display().to_string(),
            writable_clone_directory: self.checkpoint_directory.display().to_string(),
            catalog_path: self.catalog_path.display().to_string(),
            writable_clone_ready: clone_ready,
            active_fact_count,
            modified_row_count,
            serving_from_writable_clone: clone_ready && active_fact_count > 0,
        })
    }

    /// Materializes the isolated writable checkpoint clone if absent (using copy-on-write on APFS).
    pub fn ensure_writable_clone(&self) -> Result<PathBuf, Qwen4NgramStoreError> {
        if !self.base_model_directory.is_dir() {
            return Err(Qwen4NgramStoreError::MissingModelDirectory {
                model_directory: self.base_model_directory.clone(),
            });
        }
        let fingerprint = compute_base_checkpoint_fingerprint(&self.base_model_directory)?;
        if self.is_writable_clone_ready() {
            self.ensure_manifest(&fingerprint)?;
            return Ok(self.checkpoint_directory.clone());
        }
        fs::create_dir_all(&self.slot_directory).map_err(|source| {
            Qwen4NgramStoreError::FileIo {
                file_path: self.slot_directory.clone(),
                source,
            }
        })?;
        let staging_dir = self
            .slot_directory
            .join(format!("checkpoint.staging.{}", std::process::id()));
        if staging_dir.exists() {
            remove_directory_tree(&staging_dir)?;
        }
        clone_directory_copy_on_write(&self.base_model_directory, &staging_dir)?;
        fs::rename(&staging_dir, &self.checkpoint_directory).map_err(|source| {
            Qwen4NgramStoreError::FileIo {
                file_path: self.checkpoint_directory.clone(),
                source,
            }
        })?;
        self.ensure_manifest(&fingerprint)?;
        Ok(self.checkpoint_directory.clone())
    }

    fn ensure_manifest(&self, base_fingerprint: &str) -> Result<(), Qwen4NgramStoreError> {
        let manifest = WritableCloneManifest {
            model_id: self.model_id.clone(),
            base_checkpoint_fingerprint: base_fingerprint.to_owned(),
        };
        let encoded = serde_json::to_string_pretty(&manifest).map_err(|source| {
            Qwen4NgramStoreError::InvalidJson {
                file_path: self.manifest_path.clone(),
                source,
            }
        })?;
        fs::write(&self.manifest_path, encoded).map_err(|source| Qwen4NgramStoreError::FileIo {
            file_path: self.manifest_path.clone(),
            source,
        })
    }
}

/// Resolves the effective serving directory for `(state_directory, model_id, base_model_directory)`.
#[must_use]
pub fn effective_serving_model_directory(
    state_directory: &Path,
    model_id: &str,
    base_model_directory: &Path,
) -> PathBuf {
    WritableCloneSlot::resolve(state_directory, model_id, base_model_directory)
        .effective_serving_directory()
}

fn deterministic_model_slug(model_id: &str) -> String {
    let mut sanitized = String::with_capacity(model_id.len());
    for character in model_id.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.') {
            sanitized.push(character);
        } else {
            sanitized.push('_');
        }
    }
    let trimmed = sanitized.trim_matches('_');
    let stem = if trimmed.is_empty() { "qwen4" } else { trimmed };
    let mut hasher = Sha256::new();
    hasher.update(model_id.as_bytes());
    let digest_hex = encode_lowercase_hex(&hasher.finalize());
    format!("{stem}-{}", &digest_hex[..12])
}

fn compute_base_checkpoint_fingerprint(base_dir: &Path) -> Result<String, Qwen4NgramStoreError> {
    let mut hasher = Sha256::new();
    for candidate_file in [
        "config.json",
        "model.safetensors.index.json",
        "astronomical-build.json",
    ] {
        let candidate_path = base_dir.join(candidate_file);
        if candidate_path.is_file() {
            let bytes =
                fs::read(&candidate_path).map_err(|source| Qwen4NgramStoreError::FileIo {
                    file_path: candidate_path,
                    source,
                })?;
            hasher.update(candidate_file.as_bytes());
            hasher.update(&bytes);
        }
    }
    Ok(encode_lowercase_hex(&hasher.finalize()))
}

fn clone_directory_copy_on_write(
    source_directory: &Path,
    destination_directory: &Path,
) -> Result<(), Qwen4NgramStoreError> {
    #[cfg(target_os = "macos")]
    {
        // APFS `cp -cR` clones 30+ GB SafeTensors files in milliseconds with zero duplicate blocks.
        let status = Command::new("/bin/cp")
            .arg("-cR")
            .arg(source_directory)
            .arg(destination_directory)
            .status();
        if status.is_ok_and(|exit_status| exit_status.success()) {
            make_tree_owner_writable(destination_directory)?;
            return Ok(());
        }
        if destination_directory.exists() {
            let _ = remove_directory_tree(destination_directory);
        }
    }
    copy_directory_recursively(source_directory, destination_directory)?;
    make_tree_owner_writable(destination_directory)
}

fn copy_directory_recursively(
    source_directory: &Path,
    destination_directory: &Path,
) -> Result<(), Qwen4NgramStoreError> {
    fs::create_dir_all(destination_directory).map_err(|source| Qwen4NgramStoreError::FileIo {
        file_path: destination_directory.to_path_buf(),
        source,
    })?;
    let entries =
        fs::read_dir(source_directory).map_err(|source| Qwen4NgramStoreError::FileIo {
            file_path: source_directory.to_path_buf(),
            source,
        })?;
    for entry_result in entries {
        let entry = entry_result.map_err(|source| Qwen4NgramStoreError::FileIo {
            file_path: source_directory.to_path_buf(),
            source,
        })?;
        let source_path = entry.path();
        let destination_path = destination_directory.join(entry.file_name());
        if source_path.is_dir() {
            copy_directory_recursively(&source_path, &destination_path)?;
        } else {
            fs::copy(&source_path, &destination_path).map_err(|source| {
                Qwen4NgramStoreError::FileIo {
                    file_path: destination_path,
                    source,
                }
            })?;
        }
    }
    Ok(())
}

fn make_tree_owner_writable(root_directory: &Path) -> Result<(), Qwen4NgramStoreError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let entries =
            fs::read_dir(root_directory).map_err(|source| Qwen4NgramStoreError::FileIo {
                file_path: root_directory.to_path_buf(),
                source,
            })?;
        for entry_result in entries {
            let entry = entry_result.map_err(|source| Qwen4NgramStoreError::FileIo {
                file_path: root_directory.to_path_buf(),
                source,
            })?;
            let path = entry.path();
            if path.is_dir() {
                make_tree_owner_writable(&path)?;
            } else if let Ok(metadata) = fs::metadata(&path) {
                let mut permissions = metadata.permissions();
                permissions.set_mode(permissions.mode() | 0o200);
                let _ = fs::set_permissions(&path, permissions);
            }
        }
    }
    Ok(())
}

fn remove_directory_tree(target_directory: &Path) -> Result<(), Qwen4NgramStoreError> {
    fs::remove_dir_all(target_directory).map_err(|source| Qwen4NgramStoreError::FileIo {
        file_path: target_directory.to_path_buf(),
        source,
    })
}
