//! Publication entry points and idempotency rules.
//!
//! A successful return means the requested block is durably available now,
//! whichever thread called: the engine thread through the MLX-array entry
//! points, or the background writer (`publication_queue`) through the host
//! entry point. The caller may advance its parent cursor for both `Published`
//! and `AlreadyPublished`.

#[cfg(feature = "direct-mlx")]
use std::collections::HashMap;
use std::path::PathBuf;

#[cfg(feature = "direct-mlx")]
use mlx_bridge::MlxArray;
use model_primitives::performance_attribution::{PerformanceAttribution, PerformanceOperation};
#[cfg(feature = "direct-mlx")]
use runtime_integration::MlxRuntime;

use crate::astro_ssd_prompt_cache::block_key::AstroSsdPromptCacheBlockKey;
use crate::astro_ssd_prompt_cache::block_manifest::AstroSsdPromptCacheBlockManifest;
use crate::astro_ssd_prompt_cache::disk_store::AstroSsdPromptCacheDiskStore;
use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use crate::astro_ssd_prompt_cache::disk_store_file::{
    AstroSsdPromptCacheFileKind, open_without_following_symlinks,
    remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent, validate_current_file_header,
};
use crate::astro_ssd_prompt_cache::disk_store_index::{
    TrackedAstroSsdPromptCacheBlock, TrackedAstroSsdPromptCacheFile,
};
use crate::astro_ssd_prompt_cache::host_state_tensor::AstroSsdPromptCacheHostTensors;
#[cfg(feature = "direct-mlx")]
use crate::astro_ssd_prompt_cache::host_state_tensor::copy_state_tensors_to_host;

/// A missing path is a deleted file. `None` means the index does not claim
/// that file, which completeness already judged.
fn tracked_state_files_still_exist(tracked_block: &TrackedAstroSsdPromptCacheBlock) -> bool {
    tracked_state_file_still_exists(tracked_block.sequence_state_file.as_ref())
        && tracked_state_file_still_exists(tracked_block.boundary_state_file.as_ref())
}

fn tracked_state_file_still_exists(tracked_file: Option<&TrackedAstroSsdPromptCacheFile>) -> bool {
    match tracked_file {
        None => true,
        Some(tracked_file) => match std::fs::symlink_metadata(&tracked_file.file_path) {
            Ok(_) => true,
            Err(metadata_error) if metadata_error.kind() == std::io::ErrorKind::NotFound => false,
            Err(_) => true,
        },
    }
}

/// Maximum unpinned partial-tail blocks retained per `(parent, block_index, lineage_anchor_digest)`
/// so both the current turn's tail (`Turn T`) and its immediate backup (`Turn T - 1`) survive.
pub const MAX_UNPINNED_PARTIAL_TAILS_PER_LINEAGE: usize = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AstroSsdPromptCachePublicationOutcome {
    /// This call durably committed missing state.
    Published,
    /// An exact, fully validated block was already durable.
    AlreadyPublished,
}

impl AstroSsdPromptCacheDiskStore {
    #[cfg(feature = "direct-mlx")]
    pub fn publish_block(
        &self,
        runtime: &MlxRuntime,
        block_key: &AstroSsdPromptCacheBlockKey,
        parent_block_key: Option<&AstroSsdPromptCacheBlockKey>,
        sequence_state_tensors: &HashMap<String, MlxArray>,
        boundary_state_tensors: &HashMap<String, MlxArray>,
    ) -> Result<AstroSsdPromptCachePublicationOutcome, AstroSsdPromptCacheDiskStoreError> {
        let mut performance_attribution = PerformanceAttribution::disabled();
        self.publish_block_with_performance_attribution(
            runtime,
            block_key,
            parent_block_key,
            sequence_state_tensors,
            boundary_state_tensors,
            &mut performance_attribution,
        )
    }

    #[cfg(feature = "direct-mlx")]
    /// Copies the block's MLX tensors to the host on the calling thread, then
    /// publishes them synchronously through the one host write path.
    pub fn publish_block_with_performance_attribution(
        &self,
        runtime: &MlxRuntime,
        block_key: &AstroSsdPromptCacheBlockKey,
        parent_block_key: Option<&AstroSsdPromptCacheBlockKey>,
        sequence_state_tensors: &HashMap<String, MlxArray>,
        boundary_state_tensors: &HashMap<String, MlxArray>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<AstroSsdPromptCachePublicationOutcome, AstroSsdPromptCacheDiskStoreError> {
        let sequence_state_host_tensors =
            copy_state_tensors_to_host(runtime, sequence_state_tensors)?;
        let boundary_state_host_tensors =
            copy_state_tensors_to_host(runtime, boundary_state_tensors)?;
        self.publish_host_block_with_performance_attribution(
            block_key,
            parent_block_key,
            &sequence_state_host_tensors,
            &boundary_state_host_tensors,
            performance_attribution,
        )
    }

    /// Publishes a block from host copies. Touches no MLX state, so the
    /// background writer calls it.
    pub fn publish_host_block_with_performance_attribution(
        &self,
        block_key: &AstroSsdPromptCacheBlockKey,
        parent_block_key: Option<&AstroSsdPromptCacheBlockKey>,
        sequence_state_tensors: &AstroSsdPromptCacheHostTensors,
        boundary_state_tensors: &AstroSsdPromptCacheHostTensors,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<AstroSsdPromptCachePublicationOutcome, AstroSsdPromptCacheDiskStoreError> {
        self.publish_host_block_with_pin_and_performance_attribution(
            block_key,
            parent_block_key,
            sequence_state_tensors,
            boundary_state_tensors,
            false,
            performance_attribution,
        )
    }

    /// Publishes a block from host copies with an explicit pin marker without
    /// requiring a caller-owned performance attribution handle.
    pub fn publish_host_block_with_pin(
        &self,
        block_key: &AstroSsdPromptCacheBlockKey,
        parent_block_key: Option<&AstroSsdPromptCacheBlockKey>,
        sequence_state_tensors: &AstroSsdPromptCacheHostTensors,
        boundary_state_tensors: &AstroSsdPromptCacheHostTensors,
        is_pinned: bool,
    ) -> Result<AstroSsdPromptCachePublicationOutcome, AstroSsdPromptCacheDiskStoreError> {
        let mut performance_attribution = PerformanceAttribution::disabled();
        self.publish_host_block_with_pin_and_performance_attribution(
            block_key,
            parent_block_key,
            sequence_state_tensors,
            boundary_state_tensors,
            is_pinned,
            &mut performance_attribution,
        )
    }

    /// Publishes a block from host copies with an explicit pin marker.
    /// Re-publishing an existing unpinned block with `is_pinned = true`
    /// upgrades its manifest atomically.
    pub fn publish_host_block_with_pin_and_performance_attribution(
        &self,
        block_key: &AstroSsdPromptCacheBlockKey,
        parent_block_key: Option<&AstroSsdPromptCacheBlockKey>,
        sequence_state_tensors: &AstroSsdPromptCacheHostTensors,
        boundary_state_tensors: &AstroSsdPromptCacheHostTensors,
        is_pinned: bool,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<AstroSsdPromptCachePublicationOutcome, AstroSsdPromptCacheDiskStoreError> {
        // Serialize scan/quota/rename/index mutations inside this process. The
        // lock does not weaken disk validation: files can still be modified by
        // another process or by the user, so existing content is revalidated.
        let _write_operation_guard = self.lock_write_operations();
        self.prepare_active_model_storage_directories()?;
        self.validate_publication_request(
            block_key,
            parent_block_key,
            sequence_state_tensors,
            boundary_state_tensors,
        )?;

        if let Some(existing_block) = self.indexed_block_still_on_disk(&block_key.block_hash())? {
            return self.publish_over_existing_block(
                block_key,
                parent_block_key,
                &existing_block,
                boundary_state_tensors,
                is_pinned,
                performance_attribution,
            );
        }

        self.require_published_parent(block_key, parent_block_key)?;
        self.publish_new_block_transaction(
            crate::astro_ssd_prompt_cache::disk_store_block_transaction::BlockPublicationPayload {
                block_key,
                parent_block_key,
                sequence_state_tensors,
                boundary_state_tensors,
                is_pinned,
            },
            performance_attribution,
        )?;
        self.supersede_partial_tail_siblings_for_lineage(
            block_key,
            parent_block_key,
            performance_attribution,
        )?;
        Ok(AstroSsdPromptCachePublicationOutcome::Published)
    }

    /// Whether `block_hash` is durable right now, so capturing it again would
    /// only repeat the write. The index is not authority: a directory removed
    /// while this process is live used to stay "complete" here, and the next
    /// request skipped the rewrite. Deliberately does not wait for queued
    /// blocks: the engine thread asks this between queueing blocks, and a
    /// block still queued is simply queued again and found complete by the writer.
    #[must_use]
    pub fn holds_complete_block(&self, block_hash: &[u8; 32]) -> bool {
        self.holds_complete_block_with_pin(block_hash, false)
    }

    /// Like [`Self::holds_complete_block`], except that when `required_pinned`
    /// is `true` an existing unpinned block reports `false` so re-publication
    /// upgrades its manifest pin bit on disk.
    #[must_use]
    pub fn holds_complete_block_with_pin(
        &self,
        block_hash: &[u8; 32],
        required_pinned: bool,
    ) -> bool {
        let _write_operation_guard = self.lock_write_operations();
        let Ok(Some(tracked_block)) = self.indexed_block_still_on_disk(block_hash) else {
            return false;
        };
        if required_pinned && !tracked_block.is_pinned {
            return false;
        }
        if existing_block_completeness(
            self.model_contract.has_sequence_state(),
            self.model_contract.has_boundary_state(),
            &tracked_block,
        ) != ExistingBlockCompleteness::Complete
        {
            return false;
        }
        if tracked_state_files_still_exist(&tracked_block) {
            return true;
        }
        // A directory can outlive a deleted state file. Drop the whole block
        // so publication writes it again instead of refusing a topology mismatch.
        self.lock_tracked_files().remove_block(block_hash);
        false
    }

    fn validate_publication_request(
        &self,
        block_key: &AstroSsdPromptCacheBlockKey,
        parent_block_key: Option<&AstroSsdPromptCacheBlockKey>,
        sequence_state_tensors: &AstroSsdPromptCacheHostTensors,
        boundary_state_tensors: &AstroSsdPromptCacheHostTensors,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        validate_state_kind_tensor_presence(
            "sequence",
            self.model_contract.has_sequence_state(),
            sequence_state_tensors.len(),
        )?;
        validate_state_kind_tensor_presence(
            "boundary",
            self.model_contract.has_boundary_state(),
            boundary_state_tensors.len(),
        )?;
        validate_requested_block_ancestry(block_key, parent_block_key)
    }

    /// The block the index holds for `block_hash`, or `None` when it holds none
    /// or when the block's directory is gone from disk.
    fn indexed_block_still_on_disk(
        &self,
        block_hash: &[u8; 32],
    ) -> Result<Option<TrackedAstroSsdPromptCacheBlock>, AstroSsdPromptCacheDiskStoreError> {
        // The index is an acceleration structure, never authority. If its path
        // disappeared, discard the stale entry and account from disk again.
        let Some(existing_block) = self.lock_tracked_files().block(block_hash).cloned() else {
            return Ok(None);
        };
        if existing_block.block_directory_path.is_dir() {
            return Ok(Some(existing_block));
        }
        self.lock_tracked_files().remove_block(block_hash);
        self.refresh_global_astro_ssd_prompt_cache_accounting()?;
        Ok(None)
    }

    /// Publishing a block the index already holds: nothing to do when it is
    /// complete, a repair when only its boundary snapshot is missing, and a
    /// refusal when what is stored disagrees with the request.
    fn publish_over_existing_block(
        &self,
        block_key: &AstroSsdPromptCacheBlockKey,
        parent_block_key: Option<&AstroSsdPromptCacheBlockKey>,
        existing_block: &TrackedAstroSsdPromptCacheBlock,
        boundary_state_tensors: &AstroSsdPromptCacheHostTensors,
        is_pinned: bool,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<AstroSsdPromptCachePublicationOutcome, AstroSsdPromptCacheDiskStoreError> {
        let block_hash = block_key.block_hash();
        self.validate_existing_block_for_publication(block_key, parent_block_key, existing_block)?;
        if !existing_block_matches_requested_topology(
            existing_block,
            block_key.block_index(),
            parent_block_key.map(AstroSsdPromptCacheBlockKey::block_hash),
        ) {
            return Err(
                AstroSsdPromptCacheDiskStoreError::ExistingBlockTopologyMismatch { block_hash },
            );
        }
        let did_upgrade_pin =
            self.maybe_upgrade_existing_block_pin(block_hash, existing_block, is_pinned)?;
        self.apply_existing_block_completeness(
            block_key,
            existing_block,
            boundary_state_tensors,
            did_upgrade_pin,
            performance_attribution,
        )
    }

    fn apply_existing_block_completeness(
        &self,
        block_key: &AstroSsdPromptCacheBlockKey,
        existing_block: &TrackedAstroSsdPromptCacheBlock,
        boundary_state_tensors: &AstroSsdPromptCacheHostTensors,
        did_upgrade_pin: bool,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<AstroSsdPromptCachePublicationOutcome, AstroSsdPromptCacheDiskStoreError> {
        let block_hash = block_key.block_hash();
        // Idempotency is granted only after manifest and present state files
        // pass full validation. Hash equality alone cannot prove topology.
        match existing_block_completeness(
            self.model_contract.has_sequence_state(),
            self.model_contract.has_boundary_state(),
            existing_block,
        ) {
            ExistingBlockCompleteness::Complete => Ok(existing_complete_outcome(did_upgrade_pin)),
            ExistingBlockCompleteness::SequenceStateMissing => {
                Err(AstroSsdPromptCacheDiskStoreError::ExistingBlockTopologyMismatch { block_hash })
            }
            ExistingBlockCompleteness::BoundaryStateMissing => {
                // Sequence state may remain valid after retention compacts a parent
                // boundary. Reaching the same block as a leaf restores that single
                // missing file without replacing the sequence state.
                self.publish_missing_boundary_state_transaction(
                    block_key,
                    boundary_state_tensors,
                    performance_attribution,
                )?;
                Ok(AstroSsdPromptCachePublicationOutcome::Published)
            }
        }
    }

    fn maybe_upgrade_existing_block_pin(
        &self,
        block_hash: [u8; 32],
        existing_block: &TrackedAstroSsdPromptCacheBlock,
        is_pinned: bool,
    ) -> Result<bool, AstroSsdPromptCacheDiskStoreError> {
        if !is_pinned || existing_block.is_pinned {
            return Ok(false);
        }
        let upgraded_manifest = AstroSsdPromptCacheBlockManifest::read_from_block_directory(
            &existing_block.block_directory_path,
            &self.model_contract,
        )?
        .with_pinned(true);
        upgraded_manifest
            .write_atomically_to_block_directory(&existing_block.block_directory_path)?;
        self.lock_tracked_files()
            .set_block_pinned(&block_hash, true);
        self.refresh_global_astro_ssd_prompt_cache_accounting()?;
        Ok(true)
    }

    fn require_published_parent(
        &self,
        block_key: &AstroSsdPromptCacheBlockKey,
        parent_block_key: Option<&AstroSsdPromptCacheBlockKey>,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        // Children are never admitted speculatively. Requiring the parent in the
        // validated index guarantees every published non-root remains restorable.
        if let Some(parent_block_key) = parent_block_key
            && self
                .lock_tracked_files()
                .block(&parent_block_key.block_hash())
                .is_none()
        {
            return Err(AstroSsdPromptCacheDiskStoreError::ParentStateNotPublished {
                block_index: block_key.block_index(),
            });
        }
        Ok(())
    }

    /// Keeps up to `MAX_UNPINNED_PARTIAL_TAILS_PER_LINEAGE` (2) unpinned
    /// partial tails per `(block_index, parent_block_hash, lineage_anchor_digest)`
    /// so both `Turn T` and its `Turn T - 1` backup survive within a lineage
    /// while disjoint branches never evict one another. When a complete block
    /// commits, unpinned partial tails from that same lineage are subsumed and
    /// removed. Pinned blocks (`is_pinned == true`) are never superseded.
    fn supersede_partial_tail_siblings_for_lineage(
        &self,
        block_key: &AstroSsdPromptCacheBlockKey,
        parent_block_key: Option<&AstroSsdPromptCacheBlockKey>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        if !self.model_contract.has_sequence_state() {
            return Ok(());
        }
        let parent_block_hash = parent_block_key.map(AstroSsdPromptCacheBlockKey::block_hash);
        let lineage_anchor_digest = block_key.lineage_anchor_digest();
        let tracked_blocks = self.lock_tracked_files().tracked_blocks();
        let superseded_sibling_directory_paths = select_superseded_partial_tail_directories(
            &tracked_blocks,
            block_key.block_index(),
            parent_block_hash,
            lineage_anchor_digest,
            block_key.is_partial_tail(),
        );
        if superseded_sibling_directory_paths.is_empty() {
            return Ok(());
        }
        performance_attribution.measure_operation(
            PerformanceOperation::AstroSsdPromptCacheRetentionCleanup,
            |_performance_attribution| {
                superseded_sibling_directory_paths.iter().try_for_each(
                    |superseded_directory_path| {
                        remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent(
                            superseded_directory_path,
                        )
                    },
                )
            },
        )?;
        self.lock_tracked_files()
            .remove_blocks_by_directory_paths(&superseded_sibling_directory_paths);
        self.refresh_global_astro_ssd_prompt_cache_accounting()
    }

    fn validate_existing_block_for_publication(
        &self,
        block_key: &AstroSsdPromptCacheBlockKey,
        parent_block_key: Option<&AstroSsdPromptCacheBlockKey>,
        existing_block: &TrackedAstroSsdPromptCacheBlock,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        let block_hash = block_key.block_hash();
        let block_manifest = AstroSsdPromptCacheBlockManifest::read_from_block_directory(
            &existing_block.block_directory_path,
            &self.model_contract,
        )?;
        if block_manifest.block_hash().ok() != Some(block_hash)
            || block_manifest.block_index() != block_key.block_index()
            || block_manifest.parent_block_hash()
                != parent_block_key.map(AstroSsdPromptCacheBlockKey::block_hash)
        {
            return Err(
                AstroSsdPromptCacheDiskStoreError::ExistingBlockTopologyMismatch { block_hash },
            );
        }
        validate_existing_state_file(
            existing_block.sequence_state_file.as_ref(),
            AstroSsdPromptCacheFileKind::SequenceStateBlock,
            &self.model_contract,
        )?;
        validate_existing_state_file(
            existing_block.boundary_state_file.as_ref(),
            AstroSsdPromptCacheFileKind::BoundaryStateSnapshot,
            &self.model_contract,
        )?;
        Ok(())
    }
}

/// What an already-indexed block lacks, judged against the state kinds the
/// model contract requires of every block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ExistingBlockCompleteness {
    Complete,
    /// The sequence state is missing. Retention removes only a boundary
    /// snapshot and keeps sequence state, so publishing a boundary cannot
    /// repair this block and the request is refused.
    SequenceStateMissing,
    /// Only the boundary snapshot is missing, as retention leaves a compacted
    /// parent. Publishing it again restores the block.
    BoundaryStateMissing,
}

fn existing_block_completeness(
    model_requires_sequence_state: bool,
    model_requires_boundary_state: bool,
    existing_block: &TrackedAstroSsdPromptCacheBlock,
) -> ExistingBlockCompleteness {
    let sequence_state_is_complete =
        !model_requires_sequence_state || existing_block.sequence_state_file.is_some();
    let boundary_state_is_complete =
        !model_requires_boundary_state || existing_block.boundary_state_file.is_some();
    if sequence_state_is_complete && boundary_state_is_complete {
        ExistingBlockCompleteness::Complete
    } else if !sequence_state_is_complete {
        ExistingBlockCompleteness::SequenceStateMissing
    } else {
        ExistingBlockCompleteness::BoundaryStateMissing
    }
}

fn existing_complete_outcome(did_upgrade_pin: bool) -> AstroSsdPromptCachePublicationOutcome {
    if did_upgrade_pin {
        AstroSsdPromptCachePublicationOutcome::Published
    } else {
        AstroSsdPromptCachePublicationOutcome::AlreadyPublished
    }
}

fn select_superseded_partial_tail_directories(
    tracked_blocks: &[([u8; 32], TrackedAstroSsdPromptCacheBlock)],
    block_index: u32,
    parent_block_hash: Option<[u8; 32]>,
    lineage_anchor_digest: [u8; 16],
    new_block_is_partial_tail: bool,
) -> Vec<PathBuf> {
    let mut matching_unpinned_tails: Vec<([u8; 32], u32, &PathBuf)> = tracked_blocks
        .iter()
        .filter_map(|(sibling_hash, tracked_sibling)| {
            let matches_lineage = tracked_sibling.is_partial_tail
                && !tracked_sibling.is_pinned
                && tracked_sibling.block_index == block_index
                && tracked_sibling.parent_block_hash == parent_block_hash
                && tracked_sibling.lineage_anchor_digest == Some(lineage_anchor_digest);
            matches_lineage.then_some((
                *sibling_hash,
                tracked_sibling.token_count,
                &tracked_sibling.block_directory_path,
            ))
        })
        .collect();
    if !new_block_is_partial_tail {
        return matching_unpinned_tails
            .into_iter()
            .map(|(_, _, directory_path)| directory_path.clone())
            .collect();
    }
    matching_unpinned_tails.sort_by(|left_tail, right_tail| {
        right_tail
            .1
            .cmp(&left_tail.1)
            .then_with(|| left_tail.0.cmp(&right_tail.0))
    });
    matching_unpinned_tails
        .into_iter()
        .skip(MAX_UNPINNED_PARTIAL_TAILS_PER_LINEAGE)
        .map(|(_, _, directory_path)| directory_path.clone())
        .collect()
}

fn existing_block_matches_requested_topology(
    existing_block: &TrackedAstroSsdPromptCacheBlock,
    requested_block_index: u32,
    requested_parent_block_hash: Option<[u8; 32]>,
) -> bool {
    existing_block.block_index == requested_block_index
        && existing_block.parent_block_hash == requested_parent_block_hash
}

fn validate_existing_state_file(
    tracked_file: Option<
        &crate::astro_ssd_prompt_cache::disk_store_index::TrackedAstroSsdPromptCacheFile,
    >,
    file_kind: AstroSsdPromptCacheFileKind,
    model_contract: &crate::AstroSsdPromptCacheModelContract,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    let Some(tracked_file) = tracked_file else {
        return Ok(());
    };
    let state_file =
        open_without_following_symlinks(&tracked_file.file_path).map_err(|source| {
            AstroSsdPromptCacheDiskStoreError::OpenBlockFile {
                block_file_path: tracked_file.file_path.clone(),
                source,
            }
        })?;
    validate_current_file_header(
        file_kind,
        &state_file,
        &tracked_file.file_path,
        model_contract,
    )
    .map(|_header_block_token_count| ())
    .map_err(|source| AstroSsdPromptCacheDiskStoreError::ValidateBlock {
        block_file_path: tracked_file.file_path.clone(),
        source,
    })
}

fn validate_requested_block_ancestry(
    block_key: &AstroSsdPromptCacheBlockKey,
    parent_block_key: Option<&AstroSsdPromptCacheBlockKey>,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    // Root is exactly index zero with no parent. Every other block must advance
    // one ordinal from a supplied parent; gaps and alternate roots fail closed.
    let ancestry_is_valid = match (block_key.block_index(), parent_block_key) {
        (0, None) => true,
        (0, Some(_)) | (_, None) => false,
        (block_index, Some(parent_block_key)) => {
            parent_block_key.block_index().checked_add(1) == Some(block_index)
        }
    };
    if ancestry_is_valid {
        Ok(())
    } else {
        Err(
            AstroSsdPromptCacheDiskStoreError::InvalidRequestedBlockAncestry {
                block_index: block_key.block_index(),
            },
        )
    }
}

fn validate_state_kind_tensor_presence(
    state_kind: &'static str,
    expected_present: bool,
    actual_tensor_count: usize,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    if expected_present == (actual_tensor_count > 0) {
        return Ok(());
    }
    Err(
        AstroSsdPromptCacheDiskStoreError::StateKindTensorPresenceMismatch {
            state_kind,
            expected_present,
            actual_tensor_count,
        },
    )
}

#[cfg(test)]
#[path = "disk_store_write_tests.rs"]
mod disk_store_write_tests;
