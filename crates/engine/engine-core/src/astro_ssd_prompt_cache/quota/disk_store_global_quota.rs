//! One global astro SSD prompt cache byte ceiling across every model and revision.
//!
//! The quota owner operates on scan-produced units. Abandoned transactions are
//! always removed first; committed blocks are removed only as complete subtrees;
//! and directories belonging to the active publication ancestry are protected.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::astro_ssd_prompt_cache::disk_store::AstroSsdPromptCacheDiskStore;
use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use crate::astro_ssd_prompt_cache::disk_store_file::{
    AstroSsdPromptCacheFileKind, remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent,
    remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent, synchronize_directory,
};
use crate::astro_ssd_prompt_cache::disk_store_global_quota_candidate::{
    GlobalAstroSsdPromptCacheCleanupClassification, GlobalAstroSsdPromptCacheEvictionCandidate,
};
use crate::astro_ssd_prompt_cache::disk_store_global_quota_demand::{
    CommitQuotaDemand, GlobalQuotaTotals,
};
use crate::astro_ssd_prompt_cache::disk_store_global_quota_scan::{
    BlockStrandNode, directory_file_size_and_paths, scan_global_astro_ssd_prompt_cache_quota,
    scan_global_astro_ssd_prompt_cache_quota_with_protected,
};
use crate::astro_ssd_prompt_cache::startup_cleanup_evidence::AstroSsdPromptCacheStartupCleanupEvidence;

const RETIRED_SPECULATIVE_PREFILL_ASTRO_SSD_PROMPT_CACHE_DIRECTORIES: [&str; 2] = [
    "speculative_prefill_selections",
    "speculative_prefill_target_states",
];

pub(in crate::astro_ssd_prompt_cache) fn remove_retired_speculative_prefill_astro_ssd_prompt_cache_directories(
    active_model_astro_ssd_prompt_cache_directory: &Path,
    startup_cleanup_evidence: &mut AstroSsdPromptCacheStartupCleanupEvidence,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    for retired_directory_name in RETIRED_SPECULATIVE_PREFILL_ASTRO_SSD_PROMPT_CACHE_DIRECTORIES {
        let retired_directory_path =
            active_model_astro_ssd_prompt_cache_directory.join(retired_directory_name);
        let retired_directory_metadata = match fs::symlink_metadata(&retired_directory_path) {
            Ok(metadata) => metadata,
            Err(source) if source.kind() == std::io::ErrorKind::NotFound => continue,
            Err(source) => {
                return Err(AstroSsdPromptCacheDiskStoreError::ReadBlockMetadata {
                    block_file_path: retired_directory_path,
                    source,
                });
            }
        };
        let retired_bytes = if retired_directory_metadata.is_dir() {
            directory_file_size_and_paths(&retired_directory_path)?.0
        } else {
            retired_directory_metadata.len()
        };
        if retired_directory_metadata.is_dir() {
            remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent(
                &retired_directory_path,
            )?;
        } else {
            remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent(&retired_directory_path)?;
        }
        startup_cleanup_evidence
            .obsolete_format
            .record_artifact(retired_bytes);
    }
    Ok(())
}

pub(in crate::astro_ssd_prompt_cache) fn prepare_astro_ssd_prompt_cache_directory_tree(
    global_astro_ssd_prompt_cache_root_directory: &Path,
    active_model_astro_ssd_prompt_cache_directory: &Path,
    active_model_storage_directories: &[&Path],
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    // Deletion helpers recurse, so directory creation is also the trust boundary:
    // reject lexical escapes and verify every created component is a real
    // directory rather than following a symlink into user-owned data.
    reject_parent_directory_components(global_astro_ssd_prompt_cache_root_directory)?;
    reject_parent_directory_components(active_model_astro_ssd_prompt_cache_directory)?;
    fs::create_dir_all(global_astro_ssd_prompt_cache_root_directory).map_err(|source| {
        AstroSsdPromptCacheDiskStoreError::CreateAstroSsdPromptCacheDirectory {
            astro_ssd_prompt_cache_directory: global_astro_ssd_prompt_cache_root_directory
                .to_path_buf(),
            source,
        }
    })?;
    verify_real_directory(global_astro_ssd_prompt_cache_root_directory)?;
    if !active_model_astro_ssd_prompt_cache_directory
        .starts_with(global_astro_ssd_prompt_cache_root_directory)
    {
        return Err(
            AstroSsdPromptCacheDiskStoreError::ActiveAstroSsdPromptCacheDirectoryOutsideGlobalRoot {
                active_model_astro_ssd_prompt_cache_directory: active_model_astro_ssd_prompt_cache_directory
                    .to_path_buf(),
                global_astro_ssd_prompt_cache_root_directory: global_astro_ssd_prompt_cache_root_directory
                    .to_path_buf(),
            },
        );
    }
    create_descendant_directories_without_symlinks(
        global_astro_ssd_prompt_cache_root_directory,
        active_model_astro_ssd_prompt_cache_directory,
    )?;
    for active_model_storage_directory in active_model_storage_directories {
        create_descendant_directories_without_symlinks(
            global_astro_ssd_prompt_cache_root_directory,
            active_model_storage_directory,
        )?;
    }
    Ok(())
}

pub(in crate::astro_ssd_prompt_cache) fn reject_parent_directory_components(
    astro_ssd_prompt_cache_directory: &Path,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    if astro_ssd_prompt_cache_directory
        .components()
        .any(|path_component| path_component == Component::ParentDir)
    {
        return Err(
            AstroSsdPromptCacheDiskStoreError::UnsafeAstroSsdPromptCacheDirectory {
                astro_ssd_prompt_cache_directory: astro_ssd_prompt_cache_directory.to_path_buf(),
            },
        );
    }
    Ok(())
}

fn create_descendant_directories_without_symlinks(
    global_astro_ssd_prompt_cache_root_directory: &Path,
    descendant_astro_ssd_prompt_cache_directory: &Path,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    let descendant_relative_path = descendant_astro_ssd_prompt_cache_directory
        .strip_prefix(global_astro_ssd_prompt_cache_root_directory)
        .map_err(|_| {
            AstroSsdPromptCacheDiskStoreError::ActiveAstroSsdPromptCacheDirectoryOutsideGlobalRoot {
                active_model_astro_ssd_prompt_cache_directory:
                    descendant_astro_ssd_prompt_cache_directory.to_path_buf(),
                global_astro_ssd_prompt_cache_root_directory:
                    global_astro_ssd_prompt_cache_root_directory.to_path_buf(),
            }
        })?;
    let mut current_astro_ssd_prompt_cache_directory =
        global_astro_ssd_prompt_cache_root_directory.to_path_buf();
    for descendant_path_component in descendant_relative_path.components() {
        let Component::Normal(directory_name) = descendant_path_component else {
            continue;
        };
        current_astro_ssd_prompt_cache_directory.push(directory_name);
        match fs::create_dir(&current_astro_ssd_prompt_cache_directory) {
            Ok(()) => {}
            Err(source) if source.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(source) => {
                return Err(
                    AstroSsdPromptCacheDiskStoreError::CreateAstroSsdPromptCacheDirectory {
                        astro_ssd_prompt_cache_directory: current_astro_ssd_prompt_cache_directory,
                        source,
                    },
                );
            }
        }
        verify_real_directory(&current_astro_ssd_prompt_cache_directory)?;
    }
    Ok(())
}

fn verify_real_directory(
    astro_ssd_prompt_cache_directory: &Path,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    let directory_metadata =
        fs::symlink_metadata(astro_ssd_prompt_cache_directory).map_err(|source| {
            AstroSsdPromptCacheDiskStoreError::ReadBlockMetadata {
                block_file_path: astro_ssd_prompt_cache_directory.to_path_buf(),
                source,
            }
        })?;
    if directory_metadata.file_type().is_symlink() || !directory_metadata.is_dir() {
        return Err(
            AstroSsdPromptCacheDiskStoreError::UnsafeAstroSsdPromptCacheDirectory {
                astro_ssd_prompt_cache_directory: astro_ssd_prompt_cache_directory.to_path_buf(),
            },
        );
    }
    Ok(())
}

struct QuotaEvictionLoopState {
    removed_eviction_paths: HashSet<PathBuf>,
    removed_boundary_bytes_by_block_dir: HashMap<PathBuf, u64>,
    global_quota_totals: GlobalQuotaTotals,
    block_strand_nodes_by_directory: HashMap<PathBuf, BlockStrandNode>,
    startup_cleanup_evidence: AstroSsdPromptCacheStartupCleanupEvidence,
    should_record_startup_cleanup: bool,
}

impl AstroSsdPromptCacheDiskStore {
    pub(in crate::astro_ssd_prompt_cache) fn remove_unconditionally_reclaimable_startup_artifacts(
        &self,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        // Interrupted transactions and obsolete formats have no readable
        // current-format value, so cleanup is not pressure-dependent.
        let global_quota_scan = scan_global_astro_ssd_prompt_cache_quota(
            &self.global_astro_ssd_prompt_cache_root_directory,
            None,
        )?;
        let mut startup_cleanup_evidence = AstroSsdPromptCacheStartupCleanupEvidence::default();
        for stale_transaction_artifact in global_quota_scan
            .eviction_candidates_oldest_written_first
            .into_iter()
            .filter(GlobalAstroSsdPromptCacheEvictionCandidate::is_unconditionally_removable)
        {
            let Some(cleanup_classification) =
                stale_transaction_artifact.unconditional_cleanup_classification()
            else {
                continue;
            };
            remove_global_astro_ssd_prompt_cache_eviction_candidate(&stale_transaction_artifact)?;
            record_removed_startup_candidate(
                &mut startup_cleanup_evidence,
                cleanup_classification,
                &stale_transaction_artifact,
            );
            self.lock_tracked_files()
                .remove_files_by_path(stale_transaction_artifact.tracked_file_paths());
            self.lock_tracked_files().remove_blocks_by_directory_paths(
                stale_transaction_artifact.block_directory_paths(),
            );
        }
        self.record_startup_cleanup_evidence(startup_cleanup_evidence);
        self.refresh_global_astro_ssd_prompt_cache_accounting()
    }

    pub fn untrack_file_and_subtract_global_accounting(
        &self,
        astro_ssd_prompt_cache_file_kind: AstroSsdPromptCacheFileKind,
        astro_ssd_prompt_cache_file_hash: [u8; 32],
    ) {
        let removed_tracked_file = self.lock_tracked_files().remove_file(
            astro_ssd_prompt_cache_file_kind,
            &astro_ssd_prompt_cache_file_hash,
        );
        let Some(removed_tracked_file) = removed_tracked_file else {
            return;
        };
        subtract_atomic_size_bytes(
            &self.global_astro_ssd_prompt_cache_total_size_bytes,
            removed_tracked_file.file_size_bytes,
        );
        if matches!(
            astro_ssd_prompt_cache_file_kind,
            AstroSsdPromptCacheFileKind::VisualEmbedding
        ) {
            subtract_atomic_size_bytes(
                &self.global_visual_embedding_total_size_bytes,
                removed_tracked_file.file_size_bytes,
            );
        }
    }

    pub(in crate::astro_ssd_prompt_cache) fn refresh_global_astro_ssd_prompt_cache_accounting(
        &self,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        // Atomic counters are telemetry snapshots, not the source of truth.
        // Re-scan after recovery or rollback because another cleanup path may
        // have changed disk state without incrementally updating every counter.
        let global_quota_scan = scan_global_astro_ssd_prompt_cache_quota(
            &self.global_astro_ssd_prompt_cache_root_directory,
            None,
        )?;
        self.global_astro_ssd_prompt_cache_total_size_bytes
            .store(global_quota_scan.total_size_bytes, Ordering::Relaxed);
        self.global_visual_embedding_total_size_bytes.store(
            global_quota_scan.visual_embedding_total_size_bytes,
            Ordering::Relaxed,
        );
        Ok(())
    }

    pub fn rollback_newly_saved_files_after_error(
        &self,
        newly_saved_file_paths: &[PathBuf],
        original_error: AstroSsdPromptCacheDiskStoreError,
    ) -> AstroSsdPromptCacheDiskStoreError {
        let mut first_rollback_error = None;
        for newly_saved_file_path in newly_saved_file_paths {
            match remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent(newly_saved_file_path)
            {
                Ok(()) => self
                    .lock_tracked_files()
                    .remove_files_by_path(std::slice::from_ref(newly_saved_file_path)),
                Err(rollback_error) => {
                    if first_rollback_error.is_none() {
                        first_rollback_error = Some(rollback_error);
                    }
                }
            }
        }
        let accounting_refresh_error = self
            .refresh_global_astro_ssd_prompt_cache_accounting()
            .err();
        first_rollback_error
            .or(accounting_refresh_error)
            .unwrap_or(original_error)
    }

    pub fn enforce_global_astro_ssd_prompt_cache_quota(
        &self,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        self.enforce_global_astro_ssd_prompt_cache_quota_for_commit(0, 0, &[], None)
    }

    pub(in crate::astro_ssd_prompt_cache) fn enforce_startup_global_astro_ssd_prompt_cache_quota(
        &self,
        protected_block_directory_paths: &[PathBuf],
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        self.enforce_global_astro_ssd_prompt_cache_quota_for_commit_internal(
            0,
            0,
            protected_block_directory_paths,
            None,
            true,
        )
    }

    pub fn enforce_global_astro_ssd_prompt_cache_quota_for_commit(
        &self,
        additional_committed_size_bytes: u64,
        post_commit_reclaimable_size_bytes: u64,
        protected_block_directory_paths: &[PathBuf],
        excluded_directory: Option<&Path>,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        self.enforce_global_astro_ssd_prompt_cache_quota_for_commit_internal(
            additional_committed_size_bytes,
            post_commit_reclaimable_size_bytes,
            protected_block_directory_paths,
            excluded_directory,
            false,
        )
    }

    fn enforce_global_astro_ssd_prompt_cache_quota_for_commit_internal(
        &self,
        additional_committed_size_bytes: u64,
        post_commit_reclaimable_size_bytes: u64,
        protected_block_directory_paths: &[PathBuf],
        excluded_directory: Option<&Path>,
        should_record_startup_cleanup: bool,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        // Exclude the current staging directory because `additional_committed_size_bytes`
        // already accounts for it. Counting both would charge the transaction twice.
        let global_quota_scan = scan_global_astro_ssd_prompt_cache_quota_with_protected(
            &self.global_astro_ssd_prompt_cache_root_directory,
            excluded_directory,
            protected_block_directory_paths,
        )?;
        let commit_quota_demand = CommitQuotaDemand {
            additional_committed_size_bytes,
            post_commit_reclaimable_size_bytes,
            protected_block_directory_paths,
            maximum_size_bytes: self.global_astro_ssd_prompt_cache_maximum_size_bytes,
            global_astro_ssd_prompt_cache_root_directory: &self
                .global_astro_ssd_prompt_cache_root_directory,
        };
        let global_quota_totals = GlobalQuotaTotals {
            total_size_bytes: global_quota_scan.total_size_bytes,
            visual_embedding_total_size_bytes: global_quota_scan.visual_embedding_total_size_bytes,
        };
        self.store_global_quota_totals(global_quota_totals);
        let mut eviction_state = QuotaEvictionLoopState {
            removed_eviction_paths: HashSet::new(),
            removed_boundary_bytes_by_block_dir: HashMap::new(),
            global_quota_totals,
            block_strand_nodes_by_directory: global_quota_scan.block_strand_nodes_by_directory,
            startup_cleanup_evidence: AstroSsdPromptCacheStartupCleanupEvidence::default(),
            should_record_startup_cleanup,
        };
        for eviction_candidate in global_quota_scan.eviction_candidates_oldest_written_first {
            self.process_one_eviction_candidate(
                eviction_candidate,
                &commit_quota_demand,
                &mut eviction_state,
            )?;
        }
        commit_quota_demand
            .ensure_satisfied_at(eviction_state.global_quota_totals.total_size_bytes)?;
        if should_record_startup_cleanup {
            self.record_startup_cleanup_evidence(eviction_state.startup_cleanup_evidence);
        }
        Ok(())
    }

    fn process_one_eviction_candidate(
        &self,
        eviction_candidate: GlobalAstroSsdPromptCacheEvictionCandidate,
        commit_quota_demand: &CommitQuotaDemand<'_>,
        eviction_state: &mut QuotaEvictionLoopState,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        if let GlobalAstroSsdPromptCacheEvictionCandidate::InteriorBoundaryFile(boundary_file) =
            &eviction_candidate
            && interior_boundary_became_non_evictable(
                &boundary_file.block_directory_path,
                &eviction_state.block_strand_nodes_by_directory,
            )
        {
            return Ok(());
        }
        if commit_quota_demand.keeps_eviction_candidate(
            &eviction_candidate,
            &eviction_state.removed_eviction_paths,
            eviction_state.global_quota_totals.total_size_bytes,
        )? {
            return Ok(());
        }
        remove_global_astro_ssd_prompt_cache_eviction_candidate(&eviction_candidate)?;
        if eviction_state.should_record_startup_cleanup {
            let classification = eviction_candidate
                .unconditional_cleanup_classification()
                .unwrap_or(GlobalAstroSsdPromptCacheCleanupClassification::QuotaEviction);
            record_removed_startup_candidate(
                &mut eviction_state.startup_cleanup_evidence,
                classification,
                &eviction_candidate,
            );
        }
        self.reconcile_removed_eviction_candidate(
            &eviction_candidate,
            commit_quota_demand.protected_block_directory_paths,
            &mut eviction_state.removed_eviction_paths,
            &mut eviction_state.removed_boundary_bytes_by_block_dir,
            &mut eviction_state.global_quota_totals,
            &mut eviction_state.block_strand_nodes_by_directory,
        )
    }

    fn reconcile_removed_eviction_candidate(
        &self,
        removed_candidate: &GlobalAstroSsdPromptCacheEvictionCandidate,
        protected_block_directory_paths: &[PathBuf],
        removed_eviction_paths: &mut HashSet<PathBuf>,
        removed_boundary_bytes_by_block_dir: &mut HashMap<PathBuf, u64>,
        global_quota_totals: &mut GlobalQuotaTotals,
        block_strand_nodes_by_directory: &mut HashMap<PathBuf, BlockStrandNode>,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        self.forget_removed_eviction_candidate(
            removed_candidate,
            removed_eviction_paths,
            removed_boundary_bytes_by_block_dir,
            global_quota_totals,
            block_strand_nodes_by_directory,
        );
        self.prune_stranded_boundaryless_ancestors(
            removed_candidate.block_directory_paths(),
            protected_block_directory_paths,
            removed_eviction_paths,
            global_quota_totals,
            block_strand_nodes_by_directory,
        )
    }

    /// Drops a removed candidate's files and blocks from the tracked index,
    /// takes its bytes out of the running totals (avoiding double-counting
    /// interior boundary files already removed in Tier 2), remembers its paths
    /// so overlapping candidates are skipped, and publishes the new totals.
    fn forget_removed_eviction_candidate(
        &self,
        removed_candidate: &GlobalAstroSsdPromptCacheEvictionCandidate,
        removed_eviction_paths: &mut HashSet<PathBuf>,
        removed_boundary_bytes_by_block_dir: &mut HashMap<PathBuf, u64>,
        global_quota_totals: &mut GlobalQuotaTotals,
        block_strand_nodes_by_directory: &mut HashMap<PathBuf, BlockStrandNode>,
    ) {
        self.lock_tracked_files()
            .remove_files_by_path(removed_candidate.tracked_file_paths());
        self.lock_tracked_files()
            .remove_blocks_by_directory_paths(removed_candidate.block_directory_paths());
        if let GlobalAstroSsdPromptCacheEvictionCandidate::InteriorBoundaryFile(boundary_file) =
            removed_candidate
        {
            *removed_boundary_bytes_by_block_dir
                .entry(boundary_file.block_directory_path.clone())
                .or_insert(0) += boundary_file.file_size_bytes;
            if let Some(strand_node) =
                block_strand_nodes_by_directory.get_mut(&boundary_file.block_directory_path)
            {
                strand_node.requires_child_for_boundary = true;
                strand_node.remaining_size_bytes = strand_node
                    .remaining_size_bytes
                    .saturating_sub(boundary_file.file_size_bytes);
            }
            global_quota_totals.total_size_bytes = global_quota_totals
                .total_size_bytes
                .saturating_sub(boundary_file.file_size_bytes);
        } else {
            let already_subtracted_boundary_bytes: u64 = removed_candidate
                .block_directory_paths()
                .iter()
                .filter_map(|directory_path| {
                    removed_boundary_bytes_by_block_dir.remove(directory_path)
                })
                .sum();
            let incremental_bytes = removed_candidate
                .file_size_bytes()
                .saturating_sub(already_subtracted_boundary_bytes);
            global_quota_totals.total_size_bytes = global_quota_totals
                .total_size_bytes
                .saturating_sub(incremental_bytes);
            global_quota_totals.visual_embedding_total_size_bytes = global_quota_totals
                .visual_embedding_total_size_bytes
                .saturating_sub(removed_candidate.visual_embedding_size_bytes());
        }
        removed_eviction_paths.insert(removed_candidate.tie_breaker_path().to_path_buf());
        for removed_block_directory_path in removed_candidate.block_directory_paths() {
            removed_eviction_paths.insert(removed_block_directory_path.clone());
            if let Some(removed_node) =
                block_strand_nodes_by_directory.remove(removed_block_directory_path)
                && let Some(parent_dir) = removed_node.parent_directory_path
                && let Some(parent_node) = block_strand_nodes_by_directory.get_mut(&parent_dir)
            {
                parent_node
                    .surviving_child_directories
                    .remove(removed_block_directory_path);
            }
        }
        self.store_global_quota_totals(*global_quota_totals);
    }

    /// Removes any hybrid parent whose final child was just evicted while the
    /// parent had no `boundary.safetensors`, preventing stranded unrestorable
    /// leaves even after multi-child forks drain across multiple steps (#3308).
    fn prune_stranded_boundaryless_ancestors(
        &self,
        removed_block_directory_paths: &[PathBuf],
        protected_block_directory_paths: &[PathBuf],
        removed_eviction_paths: &mut HashSet<PathBuf>,
        global_quota_totals: &mut GlobalQuotaTotals,
        block_strand_nodes_by_directory: &mut HashMap<PathBuf, BlockStrandNode>,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        let mut candidate_parent_dirs: Vec<PathBuf> = block_strand_nodes_by_directory
            .iter()
            .filter_map(|(directory_path, strand_node)| {
                (strand_node.requires_child_for_boundary
                    && strand_node.surviving_child_directories.is_empty()
                    && !removed_block_directory_paths.contains(directory_path)
                    && !protected_block_directory_paths.contains(directory_path))
                .then_some(directory_path.clone())
            })
            .collect();
        while let Some(stranded_dir) = candidate_parent_dirs.pop() {
            let Some(stranded_node) = block_strand_nodes_by_directory.remove(&stranded_dir) else {
                continue;
            };
            remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent(&stranded_dir)?;
            self.lock_tracked_files()
                .remove_files_by_path(&stranded_node.tracked_file_paths);
            self.lock_tracked_files()
                .remove_blocks_by_directory_paths(std::slice::from_ref(&stranded_dir));
            removed_eviction_paths.insert(stranded_dir.clone());
            global_quota_totals.total_size_bytes = global_quota_totals
                .total_size_bytes
                .saturating_sub(stranded_node.remaining_size_bytes);
            if let Some(parent_dir) = stranded_node.parent_directory_path
                && let Some(parent_node) = block_strand_nodes_by_directory.get_mut(&parent_dir)
            {
                parent_node
                    .surviving_child_directories
                    .remove(&stranded_dir);
                if parent_node.requires_child_for_boundary
                    && parent_node.surviving_child_directories.is_empty()
                    && !protected_block_directory_paths.contains(&parent_dir)
                {
                    candidate_parent_dirs.push(parent_dir);
                }
            }
            self.store_global_quota_totals(*global_quota_totals);
        }
        Ok(())
    }

    fn store_global_quota_totals(&self, global_quota_totals: GlobalQuotaTotals) {
        self.global_astro_ssd_prompt_cache_total_size_bytes
            .store(global_quota_totals.total_size_bytes, Ordering::Relaxed);
        self.global_visual_embedding_total_size_bytes.store(
            global_quota_totals.visual_embedding_total_size_bytes,
            Ordering::Relaxed,
        );
    }
}

fn record_removed_startup_candidate(
    startup_cleanup_evidence: &mut AstroSsdPromptCacheStartupCleanupEvidence,
    cleanup_classification: GlobalAstroSsdPromptCacheCleanupClassification,
    removed_candidate: &GlobalAstroSsdPromptCacheEvictionCandidate,
) {
    let cleanup_category = match cleanup_classification {
        GlobalAstroSsdPromptCacheCleanupClassification::InterruptedTransactionRecovery => {
            &mut startup_cleanup_evidence.interrupted_transaction_recovery
        }
        GlobalAstroSsdPromptCacheCleanupClassification::ObsoleteFormat => {
            &mut startup_cleanup_evidence.obsolete_format
        }
        GlobalAstroSsdPromptCacheCleanupClassification::QuotaEviction => {
            &mut startup_cleanup_evidence.quota_eviction
        }
    };
    for _removed_artifact_index in 0..removed_candidate.removed_artifact_count() {
        cleanup_category.record_artifact(0);
    }
    cleanup_category.record_blocks(removed_candidate.removed_block_count(), 0);
    cleanup_category.byte_count = cleanup_category
        .byte_count
        .saturating_add(removed_candidate.file_size_bytes());
}

fn remove_global_astro_ssd_prompt_cache_eviction_candidate(
    global_astro_ssd_prompt_cache_eviction_candidate: &GlobalAstroSsdPromptCacheEvictionCandidate,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    match global_astro_ssd_prompt_cache_eviction_candidate {
        GlobalAstroSsdPromptCacheEvictionCandidate::StandaloneFile(
            global_astro_ssd_prompt_cache_file,
        ) => remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent(
            &global_astro_ssd_prompt_cache_file.file_path,
        ),
        GlobalAstroSsdPromptCacheEvictionCandidate::StaleDirectory(
            global_astro_ssd_prompt_cache_stale_directory,
        ) => remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent(
            &global_astro_ssd_prompt_cache_stale_directory.directory_path,
        ),
        GlobalAstroSsdPromptCacheEvictionCandidate::InteriorBoundaryFile(boundary_file) => {
            remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent(
                &boundary_file.boundary_file_path,
            )?;
            synchronize_directory(&boundary_file.block_directory_path)
        }
        GlobalAstroSsdPromptCacheEvictionCandidate::BlockSubtree(
            global_astro_ssd_prompt_cache_block_subtree,
        ) => {
            for block_directory_path in
                &global_astro_ssd_prompt_cache_block_subtree.block_directory_paths
            {
                remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent(
                    block_directory_path,
                )?;
            }
            Ok(())
        }
    }
}

fn interior_boundary_became_non_evictable(
    block_directory_path: &Path,
    block_strand_nodes_by_directory: &HashMap<PathBuf, BlockStrandNode>,
) -> bool {
    // Skip any interior boundary whose owning block was already evicted or
    // became a leaf after Tier 3/4 evicted all of its children; stripping a
    // leaf's boundary would strand an unrestorable hybrid block.
    block_strand_nodes_by_directory
        .get(block_directory_path)
        .is_none_or(|strand_node| strand_node.surviving_child_directories.is_empty())
}

fn subtract_atomic_size_bytes(atomic_size_bytes: &AtomicU64, removed_size_bytes: u64) {
    let _previous_size_bytes = atomic_size_bytes
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |current_size_bytes| {
            Some(current_size_bytes.saturating_sub(removed_size_bytes))
        })
        .unwrap_or_else(|unchanged_size_bytes| unchanged_size_bytes);
}
