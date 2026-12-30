//! The demand one commit places on the global astro SSD prompt cache quota,
//! and the eviction decisions that follow from it.
//!
//! Kept as plain arithmetic over scan-produced candidates so the decisions can
//! be tested without a disk store: the store applies them while it evicts.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use crate::astro_ssd_prompt_cache::disk_store_global_quota_candidate::GlobalAstroSsdPromptCacheEvictionCandidate;
use crate::astro_ssd_prompt_cache::disk_store_global_quota_scan::BlockStrandNode;

#[cfg(test)]
#[path = "disk_store_global_quota_demand_tests.rs"]
mod disk_store_global_quota_demand_tests;

/// The running byte totals of the astro SSD prompt cache while eviction
/// proceeds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::astro_ssd_prompt_cache) struct GlobalQuotaTotals {
    pub(in crate::astro_ssd_prompt_cache) total_size_bytes: u64,
    pub(in crate::astro_ssd_prompt_cache) visual_embedding_total_size_bytes: u64,
}

impl GlobalQuotaTotals {
    /// Takes a removed candidate's bytes out of both totals, stopping at zero
    /// so a stale scan can never make a total wrap around.
    #[cfg(test)]
    pub(in crate::astro_ssd_prompt_cache) fn subtract_candidate(
        &mut self,
        removed_candidate: &GlobalAstroSsdPromptCacheEvictionCandidate,
    ) {
        self.total_size_bytes = self
            .total_size_bytes
            .saturating_sub(removed_candidate.file_size_bytes());
        self.visual_embedding_total_size_bytes = self
            .visual_embedding_total_size_bytes
            .saturating_sub(removed_candidate.visual_embedding_size_bytes());
    }
}

/// What the commit in progress asks of the quota, with the ceiling it is
/// measured against.
pub(in crate::astro_ssd_prompt_cache) struct CommitQuotaDemand<'demand> {
    /// Bytes the commit adds once it lands.
    pub(in crate::astro_ssd_prompt_cache) additional_committed_size_bytes: u64,
    /// Bytes the commit makes redundant once it is durable. They are
    /// subtracted only in arithmetic; their actual file stays on disk until
    /// the commit becomes durable.
    pub(in crate::astro_ssd_prompt_cache) post_commit_reclaimable_size_bytes: u64,
    /// Block directories of the chain being extended, which no committed
    /// candidate may be removed from.
    pub(in crate::astro_ssd_prompt_cache) protected_block_directory_paths: &'demand [PathBuf],
    pub(in crate::astro_ssd_prompt_cache) maximum_size_bytes: u64,
    pub(in crate::astro_ssd_prompt_cache) global_astro_ssd_prompt_cache_root_directory:
        &'demand Path,
}

impl CommitQuotaDemand<'_> {
    /// The size the astro SSD prompt cache will have once the commit lands,
    /// starting from `current_committed_size_bytes`.
    pub(in crate::astro_ssd_prompt_cache) fn committed_size_after(
        &self,
        current_committed_size_bytes: u64,
    ) -> Result<u64, AstroSsdPromptCacheDiskStoreError> {
        current_committed_size_bytes
            .checked_add(self.additional_committed_size_bytes)
            .map(|size_before_post_commit_reclamation| {
                size_before_post_commit_reclamation
                    .saturating_sub(self.post_commit_reclaimable_size_bytes)
            })
            .ok_or_else(|| {
                AstroSsdPromptCacheDiskStoreError::GlobalAstroSsdPromptCacheSizeOverflow {
                    global_astro_ssd_prompt_cache_root_directory: self
                        .global_astro_ssd_prompt_cache_root_directory
                        .to_path_buf(),
                }
            })
    }

    /// Whether the quota pass skips `eviction_candidate` instead of removing
    /// it: it was already removed along with an ancestor, or it is committed
    /// content that is protected or no longer needs to go because the
    /// post-commit projection already fits. Apart from the already-removed
    /// case, interrupted transactions and obsolete formats are never kept;
    /// they are removed even when the committed projection already fits.
    pub(in crate::astro_ssd_prompt_cache) fn keeps_eviction_candidate(
        &self,
        eviction_candidate: &GlobalAstroSsdPromptCacheEvictionCandidate,
        removed_eviction_paths: &HashSet<PathBuf>,
        current_committed_size_bytes: u64,
    ) -> Result<bool, AstroSsdPromptCacheDiskStoreError> {
        if eviction_candidate_was_already_removed(eviction_candidate, removed_eviction_paths) {
            return Ok(true);
        }
        if eviction_candidate.is_unconditionally_removable() {
            return Ok(false);
        }
        if eviction_candidate
            .contains_protected_block_directory(self.protected_block_directory_paths)
        {
            return Ok(true);
        }
        // Stop deleting committed value once the post-commit projection fits.
        Ok(self.committed_size_after(current_committed_size_bytes)? <= self.maximum_size_bytes)
    }

    /// Fails when the commit still would not fit under the ceiling after the
    /// pass has removed everything it may.
    pub(in crate::astro_ssd_prompt_cache) fn ensure_satisfied_at(
        &self,
        current_committed_size_bytes: u64,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        let final_committed_size_bytes = self.committed_size_after(current_committed_size_bytes)?;
        if final_committed_size_bytes > self.maximum_size_bytes {
            return Err(
                AstroSsdPromptCacheDiskStoreError::GlobalAstroSsdPromptCacheQuotaNotSatisfied {
                    maximum_size_bytes: self.maximum_size_bytes,
                    remaining_size_bytes: final_committed_size_bytes,
                },
            );
        }
        Ok(())
    }
}

fn eviction_candidate_was_already_removed(
    global_astro_ssd_prompt_cache_eviction_candidate: &GlobalAstroSsdPromptCacheEvictionCandidate,
    removed_eviction_paths: &HashSet<PathBuf>,
) -> bool {
    // Skip a candidate only when the candidate itself (or its owning block
    // directory for an interior boundary, or its subtree root for a block
    // subtree) was already removed. Checking `.any()` across descendants of a
    // `BlockSubtree` would skip an entire dead branch as soon as its Tier-1
    // partial-tail leaf or younger child was evicted earlier in the same pass.
    if let GlobalAstroSsdPromptCacheEvictionCandidate::InteriorBoundaryFile(boundary_file) =
        global_astro_ssd_prompt_cache_eviction_candidate
        && removed_eviction_paths.contains(&boundary_file.block_directory_path)
    {
        return true;
    }
    removed_eviction_paths
        .contains(global_astro_ssd_prompt_cache_eviction_candidate.tie_breaker_path())
}

/// Subtracts only the still-surviving bytes of `removed_candidate` from
/// `global_quota_totals` and detaches removed block nodes from their parents,
/// preventing double-subtraction when a descendant leaf or interior boundary
/// was already evicted earlier in the same quota pass.
pub(in crate::astro_ssd_prompt_cache) fn subtract_removed_candidate_bytes(
    removed_candidate: &GlobalAstroSsdPromptCacheEvictionCandidate,
    removed_eviction_paths: &mut HashSet<PathBuf>,
    global_quota_totals: &mut GlobalQuotaTotals,
    block_strand_nodes_by_directory: &mut HashMap<PathBuf, BlockStrandNode>,
) -> (usize, u64) {
    match removed_candidate {
        GlobalAstroSsdPromptCacheEvictionCandidate::InteriorBoundaryFile(boundary_file) => {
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
            (0, boundary_file.file_size_bytes)
        }
        GlobalAstroSsdPromptCacheEvictionCandidate::BlockSubtree(subtree) => {
            detach_removed_block_subtree(
                &subtree.block_directory_paths,
                removed_eviction_paths,
                global_quota_totals,
                block_strand_nodes_by_directory,
            )
        }
        GlobalAstroSsdPromptCacheEvictionCandidate::StandaloneFile(_)
        | GlobalAstroSsdPromptCacheEvictionCandidate::StaleDirectory(_) => {
            let removed_bytes = removed_candidate.file_size_bytes();
            global_quota_totals.total_size_bytes = global_quota_totals
                .total_size_bytes
                .saturating_sub(removed_bytes);
            global_quota_totals.visual_embedding_total_size_bytes = global_quota_totals
                .visual_embedding_total_size_bytes
                .saturating_sub(removed_candidate.visual_embedding_size_bytes());
            (0, removed_bytes)
        }
    }
}

fn detach_removed_block_subtree(
    block_directory_paths: &[PathBuf],
    removed_eviction_paths: &mut HashSet<PathBuf>,
    global_quota_totals: &mut GlobalQuotaTotals,
    block_strand_nodes_by_directory: &mut HashMap<PathBuf, BlockStrandNode>,
) -> (usize, u64) {
    let mut surviving_blocks = 0_usize;
    let mut surviving_bytes = 0_u64;
    for block_directory_path in block_directory_paths {
        if let Some(removed_node) = block_strand_nodes_by_directory.remove(block_directory_path) {
            surviving_blocks += 1;
            surviving_bytes = surviving_bytes.saturating_add(removed_node.remaining_size_bytes);
            if let Some(parent_node) = removed_node
                .parent_directory_path
                .and_then(|parent_dir| block_strand_nodes_by_directory.get_mut(&parent_dir))
            {
                parent_node
                    .surviving_child_directories
                    .remove(block_directory_path);
            }
        }
        removed_eviction_paths.insert(block_directory_path.clone());
    }
    global_quota_totals.total_size_bytes = global_quota_totals
        .total_size_bytes
        .saturating_sub(surviving_bytes);
    (surviving_blocks, surviving_bytes)
}
