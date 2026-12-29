//! Zero-GPU disk inspection, `SELECT` SHA-256 verification, 128-shard storage map,
//! and pure-orphan `DELETE` undo restoration for Qwen4 N-gram checkpoints.

use std::collections::{BTreeMap, BTreeSet};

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
    /// Another active fact shares one of the deleted facts' trigger entities or physical N-gram rows, so GPU recompilation is required.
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

    /// Opens the N-gram inspector with `pwrite` enabled on an explicit custom N-gram model.
    pub fn open_writable_existing_clone(
        slot: WritableCloneSlot,
    ) -> Result<Self, Qwen4NgramStoreError> {
        slot.require_writable_custom_model()?;
        Self::open_with_mode(slot, true)
    }

    fn open_with_mode(
        slot: WritableCloneSlot,
        writable: bool,
    ) -> Result<Self, Qwen4NgramStoreError> {
        let target_dir = &slot.checkpoint_directory;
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
                model_directory: &self.slot.checkpoint_directory,
                catalog_path: &self.slot.catalog_path,
                is_custom_ngram_model: self.slot.is_custom_ngram_model,
                base_model_id: self.slot.base_model_id.as_deref(),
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

/// Runs `SELECT` over `catalog` and verifies every returned fact's live `.safetensors` row digests
/// and cross-fact physical row collisions.
pub fn verify_selected_facts(
    catalog: &NgramCatalogStore,
    ngram_store: &NgramShardFileStore,
    filter: &WhereClause,
) -> Result<Vec<VerifiedSelectedFact>, Qwen4NgramStoreError> {
    let matching = catalog.matching_facts(filter);
    let row_owners = index_catalog_row_owners(&catalog.facts);
    let mut live_row_memo: BTreeMap<u64, (String, f32)> = BTreeMap::new();
    let mut verified = Vec::with_capacity(matching.len());
    for fact in matching {
        verified.push(verify_single_selected_fact(
            fact,
            &row_owners,
            ngram_store,
            &mut live_row_memo,
        )?);
    }
    Ok(verified)
}

type RowOwnerIndex<'a> = BTreeMap<u64, Vec<(u64, &'a str)>>;

fn index_catalog_row_owners(facts: &[StoredNgramFact]) -> RowOwnerIndex<'_> {
    let mut owners: RowOwnerIndex<'_> = BTreeMap::new();
    for entry in facts {
        for touched in &entry.touched_rows {
            owners
                .entry(touched.global_row_id)
                .or_default()
                .push((entry.id, touched.active_sha256.as_str()));
        }
    }
    owners
}

fn verify_single_selected_fact(
    fact: &StoredNgramFact,
    row_owners: &RowOwnerIndex<'_>,
    ngram_store: &NgramShardFileStore,
    live_row_memo: &mut BTreeMap<u64, (String, f32)>,
) -> Result<VerifiedSelectedFact, Qwen4NgramStoreError> {
    let mut overwritten_row_count = 0_usize;
    let mut norm_sum = 0.0_f32;
    let mut live_writer_ids = BTreeSet::new();
    let mut mismatched_peer_ids = BTreeSet::new();
    let mut shared_peer_ids = BTreeSet::new();
    for touched in &fact.touched_rows {
        let (live_sha, l2_norm) = match live_row_memo.get(&touched.global_row_id) {
            Some(cached) => cached.clone(),
            None => {
                let inspected = ngram_store.inspect_head_row(touched.global_row_id)?;
                let entry = (sha256_of_row_bytes(&inspected.raw_bytes), inspected.l2_norm);
                live_row_memo.insert(touched.global_row_id, entry.clone());
                entry
            }
        };
        norm_sum += l2_norm;
        let is_row_intact = live_sha == touched.active_sha256;
        if !is_row_intact {
            overwritten_row_count += 1;
        }
        if let Some(peers) = row_owners.get(&touched.global_row_id) {
            for &(peer_id, peer_sha) in peers {
                if peer_id == fact.id {
                    continue;
                }
                shared_peer_ids.insert(peer_id);
                if !is_row_intact {
                    mismatched_peer_ids.insert(peer_id);
                    if peer_sha == live_sha {
                        live_writer_ids.insert(peer_id);
                    }
                }
            }
        }
    }
    let all_intact = overwritten_row_count == 0;
    let colliding_set = if !all_intact {
        if !live_writer_ids.is_empty() {
            live_writer_ids
        } else {
            mismatched_peer_ids
        }
    } else {
        shared_peer_ids
    };
    let mean_norm = if fact.touched_rows.is_empty() {
        0.0
    } else {
        norm_sum / fact.touched_rows.len() as f32
    };
    Ok(VerifiedSelectedFact {
        stored: fact.clone(),
        all_disk_rows_intact: all_intact,
        live_mean_row_l2_norm: mean_norm,
        overwritten_row_count,
        colliding_fact_ids: colliding_set.into_iter().collect(),
    })
}

/// Executes `DELETE` directly on disk in microseconds when no remaining active fact shares
/// either the deleted trigger phrase(s) or any deleted `global_row_id`; returns
/// [`DiskDeleteOutcome::RequiresGpuRecompile`] otherwise so surviving facts are cleanly recompiled.
pub fn try_delete_facts_on_disk(
    slot: &WritableCloneSlot,
    filter: &WhereClause,
) -> Result<DiskDeleteOutcome, Qwen4NgramStoreError> {
    slot.require_writable_custom_model()?;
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

/// Filesystem paths and custom-model metadata feeding [`build_ngram_database_overview`].
pub struct OverviewPaths<'a> {
    pub model_id: &'a str,
    pub model_directory: &'a std::path::Path,
    pub catalog_path: &'a std::path::Path,
    pub is_custom_ngram_model: bool,
    pub base_model_id: Option<&'a str>,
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
        model_directory: paths.model_directory.display().to_string(),
        catalog_path: paths.catalog_path.display().to_string(),
        is_custom_ngram_model: paths.is_custom_ngram_model,
        base_model_id: paths.base_model_id.map(str::to_owned),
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

/// Drains facts matching `filter` from `catalog`, returning `(removed_facts, remaining_affected_phrases)`
/// for every surviving phrase group that shares either a deleted trigger phrase or a deleted physical
/// `global_row_id` on disk.
pub fn partition_deleted_facts(
    catalog: &mut NgramCatalogStore,
    filter: &WhereClause,
) -> (Vec<StoredNgramFact>, Vec<String>) {
    let mut removed = Vec::new();
    let mut kept = Vec::with_capacity(catalog.facts.len());
    let mut deleted_phrases = BTreeSet::new();
    let mut deleted_row_ids = BTreeSet::new();
    for entry in catalog.facts.drain(..) {
        if matches_where_clause(&entry, filter) {
            deleted_phrases.insert(entry.fact.trigger_phrase().to_ascii_lowercase());
            for touched in &entry.touched_rows {
                deleted_row_ids.insert(touched.global_row_id);
            }
            removed.push(entry);
        } else {
            kept.push(entry);
        }
    }
    catalog.facts = kept;
    let mut remaining_phrases = Vec::new();
    for surviving in &catalog.facts {
        let phrase_key = surviving.fact.trigger_phrase().to_ascii_lowercase();
        let shares_phrase = deleted_phrases.contains(&phrase_key);
        let shares_row = surviving
            .touched_rows
            .iter()
            .any(|row| deleted_row_ids.contains(&row.global_row_id));
        if (shares_phrase || shares_row) && !remaining_phrases.contains(&phrase_key) {
            remaining_phrases.push(phrase_key);
        }
    }
    (removed, remaining_phrases)
}
