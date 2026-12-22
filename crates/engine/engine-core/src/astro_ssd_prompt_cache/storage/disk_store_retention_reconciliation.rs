//! Startup-only repair of retention state after an interrupted publication.
//!
//! Publication normally removes a redundant parent boundary after committing
//! its child. A crash between those operations leaves a valid but oversized
//! chain. Startup first evicts unrelated content, then finishes only this safe
//! compaction, and finally retries quota enforcement while protecting the chain.

use crate::astro_ssd_prompt_cache::disk_store::AstroSsdPromptCacheDiskStore;
use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use crate::astro_ssd_prompt_cache::disk_store_file::{
    AstroSsdPromptCacheFileKind, remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent,
    synchronize_directory,
};
use crate::astro_ssd_prompt_cache::geometric_eviction::{
    BoundaryThinningNode, plan_interior_boundary_thinning_order,
};
use crate::astro_ssd_prompt_cache::startup_cleanup_evidence::AstroSsdPromptCacheStartupCleanupEvidence;

impl AstroSsdPromptCacheDiskStore {
    pub(in crate::astro_ssd_prompt_cache) fn reconcile_startup_retention_and_global_quota(
        &self,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        // Every block validated into the active model index is protected during
        // the first quota pass. This lets unrelated models and stale artifacts
        // absorb pressure before any repair touches the active chain.
        let protected_active_block_directory_paths = self
            .lock_tracked_files()
            .tracked_blocks()
            .into_iter()
            .map(|(_, tracked_block)| tracked_block.block_directory_path)
            .collect::<Vec<_>>();
        match self.enforce_startup_global_astro_ssd_prompt_cache_quota(
            &protected_active_block_directory_paths,
        ) {
            Ok(()) => return Ok(()),
            Err(
                AstroSsdPromptCacheDiskStoreError::GlobalAstroSsdPromptCacheQuotaNotSatisfied {
                    ..
                },
            ) => {}
            Err(global_quota_error) => return Err(global_quota_error),
        }
        // Reaching this point means unprotected eviction was insufficient. Thin
        // interior hybrid boundary snapshots geometrically while keeping root,
        // pinned blocks, leaves, and the near-tail window intact.
        self.compact_active_model_parent_boundaries_for_startup_quota()?;
        self.enforce_startup_global_astro_ssd_prompt_cache_quota(
            &protected_active_block_directory_paths,
        )
    }

    fn compact_active_model_parent_boundaries_for_startup_quota(
        &self,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        if !self.model_contract.has_sequence_state() || !self.model_contract.has_boundary_state() {
            return Ok(());
        }
        let mut committed_size_bytes = self.total_size_bytes();
        let mut startup_cleanup_evidence = AstroSsdPromptCacheStartupCleanupEvidence::default();
        if committed_size_bytes <= self.global_astro_ssd_prompt_cache_maximum_size_bytes {
            return Ok(());
        }

        let tracked_blocks = self.lock_tracked_files().tracked_blocks();
        let thinning_nodes: Vec<BoundaryThinningNode> = tracked_blocks
            .iter()
            .map(|(block_hash, tracked_block)| BoundaryThinningNode {
                block_hash: *block_hash,
                parent_block_hash: tracked_block.parent_block_hash,
                block_index: tracked_block.block_index,
                has_sequence_state: tracked_block.sequence_state_file.is_some(),
                has_boundary_state: true,
                has_boundary_file: tracked_block.boundary_state_file.is_some(),
                is_pinned: tracked_block.is_pinned,
            })
            .collect();
        let reclaimable_indices = plan_interior_boundary_thinning_order(&thinning_nodes);

        for node_index in reclaimable_indices {
            if committed_size_bytes <= self.global_astro_ssd_prompt_cache_maximum_size_bytes {
                break;
            }
            let (block_hash, tracked_block) = &tracked_blocks[node_index];
            let Some(boundary_state_file) = &tracked_block.boundary_state_file else {
                continue;
            };
            remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent(
                &boundary_state_file.file_path,
            )?;
            synchronize_directory(&tracked_block.block_directory_path)?;
            self.lock_tracked_files().remove_file(
                AstroSsdPromptCacheFileKind::BoundaryStateSnapshot,
                block_hash,
            );
            committed_size_bytes =
                committed_size_bytes.saturating_sub(boundary_state_file.file_size_bytes);
            startup_cleanup_evidence
                .interrupted_transaction_recovery
                .record_artifact(boundary_state_file.file_size_bytes);
        }
        self.record_startup_cleanup_evidence(startup_cleanup_evidence);
        self.refresh_global_astro_ssd_prompt_cache_accounting()
    }
}
