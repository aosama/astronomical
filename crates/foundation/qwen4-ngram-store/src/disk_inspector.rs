//! Zero-GPU disk inspection, `SELECT` SHA-256 verification, 128-shard storage map,
//! and pure-orphan `DELETE` undo restoration for Qwen4 N-gram checkpoints.

use std::collections::BTreeMap;

use ngram_database_contract::{
    FactCompileStatus, InspectedHeadRow, NgramDatabaseOverview, ShardAtlasEntry,
    SqlExecutionOutput, StoredNgramFact, VerifiedSelectedFact, WhereClause,
};

use crate::catalog::{NgramCatalogStore, matches_where_clause, sha256_of_row_bytes};
use crate::config::Qwen4CheckpointConfig;
use crate::error::Qwen4NgramStoreError;
use crate::ngram_shard_io::NgramShardFileStore;
use crate::safetensors_index::SafetensorsShardMap;
use crate::writable_clone::WritableCloneSlot;

/// Outcome of attempting a `DELETE` on disk without loading the 35B GPU compiler.
#[derive(Clone, Debug, PartialEq)]
pub enum DiskDeleteOutcome {
    /// All matching facts were deleted and every orphaned row was restored to pre-trained bytes on disk.
    CompletedOnDisk(SqlExecutionOutput),
    /// Another active fact shares one of the deleted facts' trigger entities, so GPU recompilation is required.
    RequiresGpuRecompile,
}

/// Pure-Rust inspector over a Qwen4 model's base checkpoint or isolated writable clone.
pub struct Qwen4DiskNgramInspector {
    slot: WritableCloneSlot,
    config: Qwen4CheckpointConfig,
    shard_map: SafetensorsShardMap,
    ngram_store: NgramShardFileStore,
    catalog: NgramCatalogStore,
}

impl Qwen4DiskNgramInspector {
    /// Opens the read-only N-gram inspector against the slot's active checkpoint and catalog.
    pub fn open_readonly(slot: WritableCloneSlot) -> Result<Self, Qwen4NgramStoreError> {
        Self::open_with_mode(slot, false)
    }

    /// Opens the N-gram inspector with `pwrite` enabled on the existing writable clone.
    pub fn open_writable_existing_clone(
        slot: WritableCloneSlot,
    ) -> Result<Self, Qwen4NgramStoreError> {
        if !slot.is_writable_clone_ready() {
            return Err(Qwen4NgramStoreError::Validation {
                reason: "writable checkpoint clone has not been initialized yet".to_owned(),
            });
        }
        Self::open_with_mode(slot, true)
    }

    fn open_with_mode(
        slot: WritableCloneSlot,
        writable: bool,
    ) -> Result<Self, Qwen4NgramStoreError> {
        let target_dir = if writable {
            &slot.checkpoint_directory
        } else {
            slot.active_inspection_directory()
        };
        let mut config = Qwen4CheckpointConfig::from_model_directory(target_dir)?;
        let shard_map = SafetensorsShardMap::open(target_dir)?;
        config.reconcile_unquantized_modules(&shard_map.tensor_names());
        let ngram_store = NgramShardFileStore::open(&config, &shard_map, writable)?;
        let catalog = NgramCatalogStore::load_or_empty(&slot.catalog_path)?;
        Ok(Self {
            slot,
            config,
            shard_map,
            ngram_store,
            catalog,
        })
    }

    /// Builds `DESCRIBE NGRAM` schema, geometry, and footprint telemetry without GPU work.
    #[must_use]
    pub fn overview(&self, gpu_weights_loaded: bool) -> NgramDatabaseOverview {
        build_ngram_database_overview(
            OverviewPaths {
                model_id: &self.slot.model_id,
                base_model_directory: &self.slot.base_model_directory,
                active_checkpoint_directory: self.slot.active_inspection_directory(),
                catalog_path: &self.slot.catalog_path,
                writable_clone_ready: self.slot.is_writable_clone_ready(),
            },
            &self.config,
            &self.shard_map,
            &self.ngram_store,
            &self.catalog,
            gpu_weights_loaded,
        )
    }

    /// Lists all 128 physical N-gram shards and modified row counts per shard.
    #[must_use]
    pub fn shard_atlas(&self) -> Vec<ShardAtlasEntry> {
        let mut counts_by_shard: BTreeMap<usize, usize> = BTreeMap::new();
        for row_id in self.catalog.active_modified_row_ids() {
            if let Some((shard_index, _)) = self.ngram_store.geometry().shard_and_local_row(row_id)
            {
                *counts_by_shard.entry(shard_index).or_insert(0) += 1;
            }
        }
        self.ngram_store
            .shards()
            .iter()
            .map(|layout| ShardAtlasEntry {
                shard_index: layout.shard_index,
                shard_file_name: layout.shard_file_name.clone(),
                row_count: layout.row_count,
                first_global_row: layout.first_global_row,
                total_bytes: layout.total_shard_bytes(),
                modified_row_count: counts_by_shard
                    .get(&layout.shard_index)
                    .copied()
                    .unwrap_or(0),
            })
            .collect()
    }

    /// Inspects any single physical N-gram row `(0..160_003_584)` straight from `.safetensors`.
    pub fn inspect_raw_row(
        &self,
        global_row_id: u64,
    ) -> Result<InspectedHeadRow, Qwen4NgramStoreError> {
        self.ngram_store.inspect_head_row(global_row_id)
    }

    /// Runs `SELECT` and verifies every returned fact's live `.safetensors` bytes on storage.
    pub fn select_verified_facts(
        &self,
        filter: &WhereClause,
    ) -> Result<Vec<VerifiedSelectedFact>, Qwen4NgramStoreError> {
        verify_selected_facts(&self.catalog, &self.ngram_store, filter)
    }
}

/// Runs `SELECT` over `catalog` and verifies every returned fact's live `.safetensors` row digests.
pub fn verify_selected_facts(
    catalog: &NgramCatalogStore,
    ngram_store: &NgramShardFileStore,
    filter: &WhereClause,
) -> Result<Vec<VerifiedSelectedFact>, Qwen4NgramStoreError> {
    let matching = catalog.matching_facts(filter);
    let mut verified = Vec::with_capacity(matching.len());
    for fact in matching {
        let mut all_intact = true;
        let mut norm_sum = 0.0_f32;
        for touched in &fact.touched_rows {
            let inspected = ngram_store.inspect_head_row(touched.global_row_id)?;
            if sha256_of_row_bytes(&inspected.raw_bytes) != touched.active_sha256 {
                all_intact = false;
            }
            norm_sum += inspected.l2_norm;
        }
        let mean_norm = if fact.touched_rows.is_empty() {
            0.0
        } else {
            norm_sum / fact.touched_rows.len() as f32
        };
        verified.push(VerifiedSelectedFact {
            stored: fact.clone(),
            all_disk_rows_intact: all_intact,
            live_mean_row_l2_norm: mean_norm,
        });
    }
    Ok(verified)
}

/// Executes `DELETE` directly on disk in microseconds when no remaining sibling fact shares
/// the deleted trigger phrase(s); returns [`DiskDeleteOutcome::RequiresGpuRecompile`] otherwise.
pub fn try_delete_facts_on_disk(
    slot: &WritableCloneSlot,
    filter: &WhereClause,
) -> Result<DiskDeleteOutcome, Qwen4NgramStoreError> {
    let mut catalog = NgramCatalogStore::load_or_empty(&slot.catalog_path)?;
    let (removed_facts, remaining_sibling_phrases) = partition_deleted_facts(&mut catalog, filter);
    if removed_facts.is_empty() {
        return Err(Qwen4NgramStoreError::NotFound {
            criteria: format!("{filter:?}"),
        });
    }
    if !remaining_sibling_phrases.is_empty() {
        return Ok(DiskDeleteOutcome::RequiresGpuRecompile);
    }
    let mut inspector = Qwen4DiskNgramInspector::open_writable_existing_clone(slot.clone())?;
    inspector.catalog = catalog;
    let restored_row_count = restore_orphaned_rows(&mut inspector.catalog, &inspector.ngram_store)?;
    inspector.ngram_store.sync_all()?;
    inspector.catalog.save_atomic(&slot.catalog_path)?;
    let status_message = format!(
        "Deleted {} fact(s) and restored {restored_row_count} shard row(s) to pre-trained bytes.",
        removed_facts.len()
    );
    Ok(DiskDeleteOutcome::CompletedOnDisk(
        SqlExecutionOutput::Mutated {
            verb: "DELETE".to_owned(),
            affected_facts: removed_facts,
            restored_row_count,
            compile_status: FactCompileStatus::Locked,
            status_message,
        },
    ))
}

/// Restores every `original_row_backups` entry no longer referenced by any active fact.
pub fn restore_orphaned_rows(
    catalog: &mut NgramCatalogStore,
    ngram_store: &NgramShardFileStore,
) -> Result<usize, Qwen4NgramStoreError> {
    let active_rows = catalog.active_modified_row_ids();
    let orphaned_ids: Vec<u64> = catalog
        .original_row_backups
        .keys()
        .copied()
        .filter(|row_id| !active_rows.contains(row_id))
        .collect();
    for row_id in &orphaned_ids {
        if let Some(backup) = catalog.original_row_backups.remove(row_id) {
            ngram_store.write_raw_head_row(*row_id, &backup.original_bytes)?;
        }
    }
    Ok(orphaned_ids.len())
}

/// Filesystem paths and clone readiness feeding [`build_ngram_database_overview`].
pub struct OverviewPaths<'a> {
    pub model_id: &'a str,
    pub base_model_directory: &'a std::path::Path,
    pub active_checkpoint_directory: &'a std::path::Path,
    pub catalog_path: &'a std::path::Path,
    pub writable_clone_ready: bool,
}

/// Shared `DESCRIBE NGRAM` builder used by both zero-GPU disk inspection and open compiler sessions.
#[must_use]
pub fn build_ngram_database_overview(
    paths: OverviewPaths<'_>,
    config: &Qwen4CheckpointConfig,
    shard_map: &SafetensorsShardMap,
    ngram_store: &NgramShardFileStore,
    catalog: &NgramCatalogStore,
    gpu_weights_loaded: bool,
) -> NgramDatabaseOverview {
    let geometry = ngram_store.geometry();
    let first_shard = &ngram_store.shards()[0];
    let row_stride_bytes =
        first_shard.weight_row_bytes + first_shard.scale_row_bytes + first_shard.bias_row_bytes;
    let active_fact_count = catalog.facts.len();
    NgramDatabaseOverview {
        model_id: paths.model_id.to_owned(),
        base_model_directory: paths.base_model_directory.display().to_string(),
        active_checkpoint_directory: paths.active_checkpoint_directory.display().to_string(),
        catalog_path: paths.catalog_path.display().to_string(),
        writable_clone_ready: paths.writable_clone_ready,
        serving_from_writable_clone: paths.writable_clone_ready && active_fact_count > 0,
        ngram_layer_index: config.ngram_layer_index,
        ngram_size: config.ngram_size,
        head_count: config.ngram_head_count(),
        heads_per_order: config.ngram_heads_per_order,
        embedding_width: config.ngram_embedding_width,
        head_row_width: ngram_store.head_row_width(),
        shard_count: geometry.shard_count(),
        total_padded_rows: geometry.padded_row_count(),
        total_unpadded_rows: geometry.unpadded_row_count(),
        row_stride_bytes,
        ssd_ngram_bytes: shard_map.total_ngram_shard_bytes(),
        resident_language_bytes: shard_map.total_resident_language_bytes(),
        head_prime_moduli: geometry.head_vocabulary_sizes().to_vec(),
        hash_multipliers: ngram_store.hash_tables().multipliers().to_vec(),
        active_fact_count,
        modified_row_count: catalog.active_modified_row_ids().len(),
        gpu_weights_loaded,
    }
}

/// Drains facts matching `filter` from `catalog`, returning `(removed_facts, remaining_sibling_phrases)`.
pub fn partition_deleted_facts(
    catalog: &mut NgramCatalogStore,
    filter: &WhereClause,
) -> (Vec<StoredNgramFact>, Vec<String>) {
    let mut removed = Vec::new();
    let mut kept = Vec::with_capacity(catalog.facts.len());
    let mut affected_phrases = Vec::new();
    for entry in catalog.facts.drain(..) {
        if matches_where_clause(&entry, filter) {
            let phrase_key = entry.fact.trigger_phrase().to_ascii_lowercase();
            if !affected_phrases.contains(&phrase_key) {
                affected_phrases.push(phrase_key);
            }
            removed.push(entry);
        } else {
            kept.push(entry);
        }
    }
    catalog.facts = kept;
    let remaining_phrases = affected_phrases
        .into_iter()
        .filter(|phrase_key| {
            catalog
                .facts
                .iter()
                .any(|fact| fact.fact.trigger_phrase().eq_ignore_ascii_case(phrase_key))
        })
        .collect();
    (removed, remaining_phrases)
}
