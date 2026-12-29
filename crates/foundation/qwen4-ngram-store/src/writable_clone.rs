//! Explicit user-named customized Qwen4 N-gram model creation and read-only base protection.
//!
//! Base installed models remain 100% read-only and are never redirected behind the scenes.
//! To compile facts into Qwen4's Layer-1 PLE N-gram shards, the user explicitly creates a
//! distinct named model under `<models_directory>/local/<custom_model_id>` via APFS
//! copy-on-write (`cp -cR`, with byte-copy fallback elsewhere). Because its directory leaf
//! equals `<custom_model_id>`, Astronomical's standard model discovery, Chat model picker,
//! `/v1/models`, `astro_ssd_prompt_cache`, and worker tokenizer validation treat it as a
//! first-class standalone model alongside the untouched base checkpoint.

use std::fs;
use std::path::{Path, PathBuf};

use lowercase_hex::encode_lowercase_hex;
use ngram_database_contract::NgramModelSlotSummary;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::catalog::NgramCatalogStore;
use crate::error::Qwen4NgramStoreError;

const CUSTOM_MODELS_OWNER_DIRECTORY: &str = "local";
const CATALOG_FILE_NAME: &str = ".astronomical-ngram-catalog.json";
const CUSTOM_MANIFEST_FILE_NAME: &str = ".astronomical-ngram-custom.json";
const UPSTREAM_LIBRARY_PROVENANCE_FILE: &str = ".astronomical-library-provenance.json";
const MAXIMUM_CUSTOM_MODEL_ID_CHARS: usize = 96;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct CustomNgramModelManifest {
    custom_model_id: String,
    base_model_id: String,
    base_checkpoint_fingerprint: String,
}

/// Resolved filesystem layout and write-eligibility for one discovered Qwen4 N-gram model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WritableCloneSlot {
    pub model_id: String,
    pub checkpoint_directory: PathBuf,
    pub catalog_path: PathBuf,
    pub is_custom_ngram_model: bool,
    pub base_model_id: Option<String>,
}

impl WritableCloneSlot {
    /// Inspects an existing discovered Qwen4 model folder (either a read-only base checkpoint
    /// or a user-created custom N-gram model carrying `.astronomical-ngram-custom.json`).
    #[must_use]
    pub fn inspect_model(model_id: &str, model_directory: &Path) -> Self {
        let manifest_path = model_directory.join(CUSTOM_MANIFEST_FILE_NAME);
        let parsed_manifest = fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<CustomNgramModelManifest>(&raw).ok());
        let is_custom_ngram_model = parsed_manifest.is_some();
        let base_model_id = parsed_manifest.map(|manifest| manifest.base_model_id);
        Self {
            model_id: model_id.to_owned(),
            checkpoint_directory: model_directory.to_path_buf(),
            catalog_path: model_directory.join(CATALOG_FILE_NAME),
            is_custom_ngram_model,
            base_model_id,
        }
    }

    /// Ensures this slot is an explicit user-named custom N-gram model before allowing mutations.
    pub fn require_writable_custom_model(&self) -> Result<(), Qwen4NgramStoreError> {
        if self.is_custom_ngram_model {
            return Ok(());
        }
        Err(Qwen4NgramStoreError::Validation {
            reason: format!(
                "base model `{}` is read-only; create a distinct named custom N-gram model first",
                self.model_id
            ),
        })
    }

    /// Summarizes the model's custom/base status and active fact counts without GPU work.
    pub fn summarize(&self) -> Result<NgramModelSlotSummary, Qwen4NgramStoreError> {
        let catalog = NgramCatalogStore::load_or_empty(&self.catalog_path)?;
        Ok(NgramModelSlotSummary {
            model_id: self.model_id.clone(),
            model_directory: self.checkpoint_directory.display().to_string(),
            catalog_path: self.catalog_path.display().to_string(),
            is_custom_ngram_model: self.is_custom_ngram_model,
            base_model_id: self.base_model_id.clone(),
            active_fact_count: catalog.facts.len(),
            modified_row_count: catalog.active_modified_row_ids().len(),
        })
    }
}

/// Validates `custom_model_id` and materializes `<models_directory>/local/<custom_model_id>`
/// from `(base_model_id, base_model_directory)` via APFS copy-on-write (`cp -cR`).
pub fn create_custom_ngram_model(
    models_directory: &Path,
    base_model_id: &str,
    base_model_directory: &Path,
    custom_model_id: &str,
) -> Result<WritableCloneSlot, Qwen4NgramStoreError> {
    let trimmed_name = validate_custom_model_id(custom_model_id, base_model_id)?;
    if !base_model_directory.is_dir() {
        return Err(Qwen4NgramStoreError::MissingModelDirectory {
            model_directory: base_model_directory.to_path_buf(),
        });
    }
    let owner_dir = models_directory.join(CUSTOM_MODELS_OWNER_DIRECTORY);
    let destination_dir = owner_dir.join(trimmed_name);
    if destination_dir.exists() {
        return Err(Qwen4NgramStoreError::Validation {
            reason: format!("model `{trimmed_name}` already exists"),
        });
    }
    fs::create_dir_all(&owner_dir).map_err(|source| Qwen4NgramStoreError::FileIo {
        file_path: owner_dir.clone(),
        source,
    })?;
    let staging_dir = owner_dir.join(format!(".staging-{trimmed_name}-{}", std::process::id()));
    if staging_dir.exists() {
        remove_directory_tree(&staging_dir)?;
    }
    clone_directory_copy_on_write(base_model_directory, &staging_dir)?;
    strip_upstream_download_metadata(&staging_dir);
    write_custom_manifest_and_catalog(
        &staging_dir,
        trimmed_name,
        base_model_id,
        base_model_directory,
    )?;
    fs::rename(&staging_dir, &destination_dir).map_err(|source| Qwen4NgramStoreError::FileIo {
        file_path: destination_dir.clone(),
        source,
    })?;
    Ok(WritableCloneSlot::inspect_model(
        trimmed_name,
        &destination_dir,
    ))
}

/// Validates a user-chosen model identifier for safe single-segment directory creation.
pub fn validate_custom_model_id<'a>(
    raw_custom_model_id: &'a str,
    base_model_id: &str,
) -> Result<&'a str, Qwen4NgramStoreError> {
    let trimmed = raw_custom_model_id.trim();
    if trimmed.is_empty() || trimmed.len() > MAXIMUM_CUSTOM_MODEL_ID_CHARS {
        return Err(Qwen4NgramStoreError::Validation {
            reason: format!(
                "custom model name must be 1..={MAXIMUM_CUSTOM_MODEL_ID_CHARS} characters"
            ),
        });
    }
    if trimmed.starts_with('.') || trimmed.starts_with('-') {
        return Err(Qwen4NgramStoreError::Validation {
            reason: "custom model name must start with an ASCII letter or digit".to_owned(),
        });
    }
    if !trimmed
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'))
    {
        return Err(Qwen4NgramStoreError::Validation {
            reason: "custom model name may contain only ASCII letters, digits, `-`, `_`, and `.`"
                .to_owned(),
        });
    }
    if trimmed.eq_ignore_ascii_case(base_model_id.trim()) {
        return Err(Qwen4NgramStoreError::Validation {
            reason: "custom model name must be distinct from the base model name".to_owned(),
        });
    }
    Ok(trimmed)
}

fn strip_upstream_download_metadata(staging_dir: &Path) {
    let provenance_file = staging_dir.join(UPSTREAM_LIBRARY_PROVENANCE_FILE);
    if provenance_file.exists() {
        let _ = fs::remove_file(provenance_file);
    }
    let hf_cache_dir = staging_dir.join(".cache");
    if hf_cache_dir.exists() {
        let _ = fs::remove_dir_all(hf_cache_dir);
    }
}

fn write_custom_manifest_and_catalog(
    staging_dir: &Path,
    custom_model_id: &str,
    base_model_id: &str,
    base_model_directory: &Path,
) -> Result<(), Qwen4NgramStoreError> {
    let source_slot = WritableCloneSlot::inspect_model(base_model_id, base_model_directory);
    let root_base_id = source_slot
        .base_model_id
        .unwrap_or_else(|| base_model_id.to_owned());
    let fingerprint = compute_base_checkpoint_fingerprint(base_model_directory)?;
    let manifest = CustomNgramModelManifest {
        custom_model_id: custom_model_id.to_owned(),
        base_model_id: root_base_id,
        base_checkpoint_fingerprint: fingerprint,
    };
    let manifest_path = staging_dir.join(CUSTOM_MANIFEST_FILE_NAME);
    let encoded = serde_json::to_string_pretty(&manifest).map_err(|source| {
        Qwen4NgramStoreError::InvalidJson {
            file_path: manifest_path.clone(),
            source,
        }
    })?;
    fs::write(&manifest_path, encoded).map_err(|source| Qwen4NgramStoreError::FileIo {
        file_path: manifest_path,
        source,
    })?;
    let catalog_path = staging_dir.join(CATALOG_FILE_NAME);
    if !catalog_path.is_file() {
        NgramCatalogStore::load_or_empty(&catalog_path)?.save_atomic(&catalog_path)?;
    }
    Ok(())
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
        use std::process::Command;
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
