//! Persistent N-gram fact catalog and byte-exact `.safetensors` row undo journal.
//!
//! Before `INSERT` writes a single byte to any `global_row_id` in Qwen4's
//! writable checkpoint clone, the original `72`-byte `(weight, scales, biases)` slice
//! is recorded once in `original_row_backups`. Deleting all facts touching that
//! row restores the exact pre-trained bytes and verifies their SHA-256 digest.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use lowercase_hex::encode_lowercase_hex;
use ngram_database_contract::{QuantizedHeadRowBytes, StoredNgramFact, WhereClause};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::Qwen4NgramStoreError;

/// Byte-exact pre-trained backup of one physical `72`-byte N-gram head row.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct OriginalRowBackup {
    pub global_row_id: u64,
    pub original_sha256: String,
    pub original_bytes: QuantizedHeadRowBytes,
}

/// Persistent catalog and undo journal serialized atomically inside Astronomical's state directory.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NgramCatalogStore {
    pub next_fact_id: u64,
    pub facts: Vec<StoredNgramFact>,
    pub original_row_backups: BTreeMap<u64, OriginalRowBackup>,
}

impl NgramCatalogStore {
    /// Loads the catalog from `path`, or creates an empty catalog if `path` does not exist yet.
    pub fn load_or_empty(path: &Path) -> Result<Self, Qwen4NgramStoreError> {
        if !path.exists() {
            return Ok(Self {
                next_fact_id: 1,
                facts: Vec::new(),
                original_row_backups: BTreeMap::new(),
            });
        }
        let raw_json = fs::read_to_string(path).map_err(|source| Qwen4NgramStoreError::FileIo {
            file_path: path.to_path_buf(),
            source,
        })?;
        serde_json::from_str(&raw_json).map_err(|source| Qwen4NgramStoreError::InvalidJson {
            file_path: path.to_path_buf(),
            source,
        })
    }

    /// Saves the catalog atomically via temporary file + rename so crashes never corrupt state.
    pub fn save_atomic(&self, path: &Path) -> Result<(), Qwen4NgramStoreError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|source| Qwen4NgramStoreError::FileIo {
                file_path: parent.to_path_buf(),
                source,
            })?;
        }
        let temp_path = path.with_extension("json.tmp");
        let serialized = serde_json::to_string_pretty(self).map_err(|source| {
            Qwen4NgramStoreError::InvalidJson {
                file_path: path.to_path_buf(),
                source,
            }
        })?;
        fs::write(&temp_path, serialized).map_err(|source| Qwen4NgramStoreError::FileIo {
            file_path: temp_path.clone(),
            source,
        })?;
        fs::rename(&temp_path, path).map_err(|source| Qwen4NgramStoreError::FileIo {
            file_path: path.to_path_buf(),
            source,
        })
    }

    /// Allocates the next monotonic fact ID.
    pub fn allocate_id(&mut self) -> u64 {
        if self.next_fact_id == 0 {
            self.next_fact_id = 1;
        }
        let allocated_id = self.next_fact_id;
        self.next_fact_id += 1;
        allocated_id
    }

    /// Records `original_bytes` only on the very first edit to `global_row_id` so subsequent
    /// `UPDATE`s retain the true pre-trained backup.
    pub fn ensure_original_backup(
        &mut self,
        global_row_id: u64,
        original_bytes: QuantizedHeadRowBytes,
    ) -> String {
        let entry = self
            .original_row_backups
            .entry(global_row_id)
            .or_insert_with(|| OriginalRowBackup {
                global_row_id,
                original_sha256: sha256_of_row_bytes(&original_bytes),
                original_bytes,
            });
        entry.original_sha256.clone()
    }

    /// Set of all `global_row_id` slots currently modified by active facts.
    #[must_use]
    pub fn active_modified_row_ids(&self) -> BTreeSet<u64> {
        self.facts
            .iter()
            .flat_map(|fact| fact.touched_rows.iter().map(|row| row.global_row_id))
            .collect()
    }

    /// Filters active facts matching `clause`.
    #[must_use]
    pub fn matching_facts(&self, clause: &WhereClause) -> Vec<&StoredNgramFact> {
        self.facts
            .iter()
            .filter(|entry| matches_where_clause(entry, clause))
            .collect()
    }
}

/// Checks whether `entry` satisfies every populated field of `clause`.
#[must_use]
pub fn matches_where_clause(entry: &StoredNgramFact, clause: &WhereClause) -> bool {
    if let Some(target_id) = clause.id
        && entry.id != target_id
    {
        return false;
    }
    if let Some(ref target_phrase) = clause.entity_or_phrase
        && !entry
            .fact
            .trigger_phrase()
            .eq_ignore_ascii_case(target_phrase.trim())
    {
        return false;
    }
    if let Some(ref target_relation) = clause.relation {
        match entry.fact.relation_label() {
            Some(relation) if relation.eq_ignore_ascii_case(target_relation.trim()) => {}
            _ => return false,
        }
    }
    true
}

/// Computes lowercase hex SHA-256 over `[packed_weight | scales | biases]`.
#[must_use]
pub fn sha256_of_row_bytes(row_bytes: &QuantizedHeadRowBytes) -> String {
    let mut hasher = Sha256::new();
    hasher.update(&row_bytes.packed_weight_bytes);
    hasher.update(&row_bytes.scale_bytes);
    hasher.update(&row_bytes.bias_bytes);
    encode_lowercase_hex(&hasher.finalize())
}
