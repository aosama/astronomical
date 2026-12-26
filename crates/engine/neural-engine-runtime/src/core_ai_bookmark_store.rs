//! Persistent `AIModel.bookmarkData` ledger inside
//! `astro_neural_engine_program_cache` for macOS 27+ `CoreAI` specializations
//! (issue #3544).
//!
//! When a portable `.aimodel` is specialized once with
//! `AIModel.specialize(..., cachePolicy: .persistent)`, `CoreAI` returns an
//! opaque `bookmarkData` token resolving directly to the persistent Apple
//! Neural Engine program without touching `aned`'s `3.50 GB` LRU
//! `coreml_model_cache`. This ledger binds each bookmark to its source asset
//! digest, `AIModel.deviceArchitectureName`, and macOS build version so stale
//! entries are automatically invalidated and evicted after a model update, OS
//! upgrade, or Mac migration.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use lowercase_hex::encode_lowercase_hex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const CORE_AI_BOOKMARKS_FILE_NAME: &str = "coreai-bookmarks.json";
const TEMPORARY_BOOKMARKS_FILE_NAME: &str = ".coreai-bookmarks.json.tmp";
const BOOKMARK_LEDGER_VERSION: u32 = 1;

/// Environment and content fingerprint a persisted `CoreAI` bookmark is valid for.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreAiBookmarkStamp {
    pub source_content_sha256: String,
    pub device_architecture: String,
    pub macos_build_version: String,
    pub prefer_neural_engine: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StoredBookmarkEntry {
    stamp: CoreAiBookmarkStamp,
    bookmark_base64: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct BookmarkLedgerDocument {
    version: u32,
    entries: BTreeMap<String, StoredBookmarkEntry>,
}

/// Manages `coreai-bookmarks.json` inside an `astro_neural_engine_program_cache`
/// directory.
#[derive(Clone, Debug)]
pub struct CoreAiBookmarkStore {
    ledger_path: PathBuf,
}

impl CoreAiBookmarkStore {
    #[must_use]
    pub fn new(astro_neural_engine_program_cache_directory: &Path) -> Self {
        Self {
            ledger_path: astro_neural_engine_program_cache_directory
                .join(CORE_AI_BOOKMARKS_FILE_NAME),
        }
    }

    #[must_use]
    pub fn ledger_path(&self) -> &Path {
        &self.ledger_path
    }

    /// Looks up the `AIModel.bookmarkData` bytes for `source_model_path` when its
    /// recorded [`CoreAiBookmarkStamp`] matches `expected_stamp`.
    ///
    /// If a stale entry exists with a different stamp, `evict_stale_bookmark` is
    /// invoked with the old bookmark bytes and the stale record is removed from
    /// disk so `AIModelCache` never leaks orphaned persistent specializations.
    pub fn lookup_valid_bookmark<F>(
        &self,
        source_model_path: &Path,
        expected_stamp: &CoreAiBookmarkStamp,
        mut evict_stale_bookmark: F,
    ) -> Option<Vec<u8>>
    where
        F: FnMut(&[u8]),
    {
        let key = canonical_model_key(source_model_path);
        let mut ledger = self.read_ledger();
        let entry = ledger.entries.get(&key)?;
        let decoded_bytes = BASE64_STANDARD.decode(&entry.bookmark_base64).ok();
        if &entry.stamp == expected_stamp
            && let Some(valid_bytes) = decoded_bytes.as_ref()
            && !valid_bytes.is_empty()
        {
            return Some(valid_bytes.clone());
        }
        if let Some(stale_bytes) = decoded_bytes
            && !stale_bytes.is_empty()
        {
            evict_stale_bookmark(&stale_bytes);
        }
        ledger.entries.remove(&key);
        let _ = self.write_ledger(&ledger);
        None
    }

    /// Records `bookmark_data` for `source_model_path` under `stamp` atomically.
    pub fn record_bookmark(
        &self,
        source_model_path: &Path,
        stamp: CoreAiBookmarkStamp,
        bookmark_data: &[u8],
    ) -> std::io::Result<()> {
        if bookmark_data.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "CoreAI bookmark_data cannot be empty",
            ));
        }
        let key = canonical_model_key(source_model_path);
        let mut ledger = self.read_ledger();
        ledger.version = BOOKMARK_LEDGER_VERSION;
        ledger.entries.insert(
            key,
            StoredBookmarkEntry {
                stamp,
                bookmark_base64: BASE64_STANDARD.encode(bookmark_data),
            },
        );
        self.write_ledger(&ledger)
    }

    /// Removes a recorded bookmark entry and returns its bytes if present.
    pub fn remove_bookmark(&self, source_model_path: &Path) -> std::io::Result<Option<Vec<u8>>> {
        let key = canonical_model_key(source_model_path);
        let mut ledger = self.read_ledger();
        let removed = ledger
            .entries
            .remove(&key)
            .and_then(|entry| BASE64_STANDARD.decode(&entry.bookmark_base64).ok());
        self.write_ledger(&ledger)?;
        Ok(removed)
    }

    fn read_ledger(&self) -> BookmarkLedgerDocument {
        let Ok(raw_bytes) = fs::read(&self.ledger_path) else {
            return BookmarkLedgerDocument {
                version: BOOKMARK_LEDGER_VERSION,
                entries: BTreeMap::new(),
            };
        };
        match serde_json::from_slice::<BookmarkLedgerDocument>(&raw_bytes) {
            Ok(doc) if doc.version == BOOKMARK_LEDGER_VERSION => doc,
            _ => BookmarkLedgerDocument {
                version: BOOKMARK_LEDGER_VERSION,
                entries: BTreeMap::new(),
            },
        }
    }

    fn write_ledger(&self, ledger: &BookmarkLedgerDocument) -> std::io::Result<()> {
        let Some(parent) = self.ledger_path.parent() else {
            return Ok(());
        };
        fs::create_dir_all(parent)?;
        let temp_path = parent.join(TEMPORARY_BOOKMARKS_FILE_NAME);
        let encoded = serde_json::to_vec_pretty(ledger)?;
        fs::write(&temp_path, encoded)?;
        fs::rename(&temp_path, &self.ledger_path)
    }
}

/// Computes a deterministic SHA-256 digest over a `.aimodel` file or package
/// directory tree (sorted relative paths + file contents) so edits or model
/// updates invalidate stale `CoreAI` bookmarks immediately.
pub fn compute_aimodel_content_sha256(aimodel_path: &Path) -> std::io::Result<String> {
    let mut hasher = Sha256::new();
    if aimodel_path.is_file() {
        hash_single_file(aimodel_path, &mut hasher)?;
    } else if aimodel_path.is_dir() {
        let mut relative_files = Vec::new();
        collect_relative_files(aimodel_path, aimodel_path, &mut relative_files)?;
        relative_files.sort();
        for relative_path in relative_files {
            hasher.update(relative_path.to_string_lossy().as_bytes());
            hasher.update([0_u8]);
            hash_single_file(&aimodel_path.join(&relative_path), &mut hasher)?;
        }
    } else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "CoreAI model path does not exist: {}",
                aimodel_path.display()
            ),
        ));
    }
    Ok(encode_lowercase_hex(&hasher.finalize()))
}

fn collect_relative_files(
    root: &Path,
    current: &Path,
    files_out: &mut Vec<PathBuf>,
) -> std::io::Result<()> {
    for entry in fs::read_dir(current)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_relative_files(root, &path, files_out)?;
        } else if path.is_file()
            && let Ok(rel) = path.strip_prefix(root)
        {
            files_out.push(rel.to_path_buf());
        }
    }
    Ok(())
}

fn hash_single_file(file_path: &Path, hasher: &mut Sha256) -> std::io::Result<()> {
    let mut file = fs::File::open(file_path)?;
    let mut chunk_buffer = [0_u8; 64 * 1024];
    loop {
        let bytes_read = file.read(&mut chunk_buffer)?;
        if bytes_read == 0 {
            return Ok(());
        }
        hasher.update(&chunk_buffer[..bytes_read]);
    }
}

fn canonical_model_key(path: &Path) -> String {
    fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
#[path = "core_ai_bookmark_store_tests.rs"]
mod tests;
