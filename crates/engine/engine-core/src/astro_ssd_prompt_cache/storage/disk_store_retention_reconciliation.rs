//! Startup-only reconciliation of global `astro_ssd_prompt_cache` quota.
//!
//! Startup first protects every validated block of the active model so
//! unrelated models, stale artifacts, and visual embeddings absorb pressure
//! first (and Tiers 5-6 thin redundant hybrid boundaries if needed). If the
//! active model's own blocks still exceed the configured ceiling (for example
//! after lowering the quota), a second pass lifts blanket protection so the
//! oldest unpinned subtrees evict cleanly instead of failing store startup.

use crate::astro_ssd_prompt_cache::disk_store::AstroSsdPromptCacheDiskStore;
use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;

impl AstroSsdPromptCacheDiskStore {
    pub(in crate::astro_ssd_prompt_cache) fn reconcile_startup_retention_and_global_quota(
        &self,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        // Every block validated into the active model index is protected during
        // the first quota pass. This lets unrelated models and stale artifacts
        // absorb pressure before any repair touches the active model.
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
        // Reaching this point means evicting unrelated models and thinning
        // eligible active-model interior boundaries was still insufficient
        // (e.g., user lowered the quota below the active model's sequence-state
        // footprint). Lift blanket active-model protection so the oldest
        // unpinned subtrees evict cleanly instead of failing cache startup.
        self.enforce_startup_global_astro_ssd_prompt_cache_quota(&[])
    }
}
