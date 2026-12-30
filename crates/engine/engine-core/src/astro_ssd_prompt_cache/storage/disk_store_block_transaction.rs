//! Crash-safe publication transactions for format-11 block directories.
//!
//! A complete block follows this order:
//! 1. write every state file and the manifest into a unique staging directory;
//! 2. synchronize that directory so its contents survive a crash;
//! 3. reserve global quota while protecting the chain being extended;
//! 4. atomically rename the staging directory to its content hash;
//! 5. synchronize `blocks/`, then expose the block through the in-memory index;
//! 6. reclaim a redundant parent boundary only after the child is durable.
//!
//! Reordering those steps can expose half-written state, break ancestry, or
//! delete the only restorable boundary during an interrupted publication.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use model_primitives::performance_attribution::{PerformanceAttribution, PerformanceOperation};

use crate::astro_ssd_prompt_cache::block_key::AstroSsdPromptCacheBlockKey;
use crate::astro_ssd_prompt_cache::block_manifest::{
    AstroSsdPromptCacheBlockManifest, BLOCK_MANIFEST_FILE_NAME, BOUNDARY_STATE_FILE_NAME,
    SEQUENCE_STATE_FILE_NAME,
};
use crate::astro_ssd_prompt_cache::disk_store::AstroSsdPromptCacheDiskStore;
use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use crate::astro_ssd_prompt_cache::disk_store_file::{
    StagedAstroSsdPromptCacheStateFile, read_file_size_bytes,
    remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent,
    save_direct_safetensors_file_with_name, synchronize_directory,
};
use crate::astro_ssd_prompt_cache::disk_store_index::{
    TrackedAstroSsdPromptCacheBlock, TrackedAstroSsdPromptCacheFile,
};
use crate::astro_ssd_prompt_cache::host_state_tensor::AstroSsdPromptCacheHostTensors;

/// Borrowed inputs shared across one block publication transaction.
pub(in crate::astro_ssd_prompt_cache) struct BlockPublicationPayload<'a> {
    pub(in crate::astro_ssd_prompt_cache) block_key: &'a AstroSsdPromptCacheBlockKey,
    pub(in crate::astro_ssd_prompt_cache) parent_block_key: Option<&'a AstroSsdPromptCacheBlockKey>,
    pub(in crate::astro_ssd_prompt_cache) sequence_state_tensors:
        &'a AstroSsdPromptCacheHostTensors,
    pub(in crate::astro_ssd_prompt_cache) boundary_state_tensors:
        &'a AstroSsdPromptCacheHostTensors,
    pub(in crate::astro_ssd_prompt_cache) is_pinned: bool,
}

impl AstroSsdPromptCacheDiskStore {
    pub(in crate::astro_ssd_prompt_cache) fn publish_new_block_transaction(
        &self,
        payload: BlockPublicationPayload<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        // The final name is deterministic, but staging must be unique so a
        // crashed writer cannot be mistaken for a committed block on restart.
        let block_directory_name =
            lowercase_hex::encode_lowercase_hex(&payload.block_key.block_hash());
        let final_block_directory = self.blocks_directory.join(&block_directory_name);
        let staging_block_directory =
            unique_staging_block_directory(&self.blocks_directory, &block_directory_name);

        let staged_files = self.stage_and_admit_block(
            &payload,
            performance_attribution,
            &staging_block_directory,
            &final_block_directory,
        )?;
        self.commit_and_publish_block(
            &payload,
            &staging_block_directory,
            &final_block_directory,
            staged_files,
            performance_attribution,
        )?;
        self.refresh_global_astro_ssd_prompt_cache_accounting()?;
        Ok(())
    }

    /// Stages the complete block and admits it under the global quota:
    /// creates the unique staging directory, writes and validates every state
    /// file, synchronizes the staging directory, enforces the quota eviction
    /// with the parent-boundary reclaim and protected ancestry in play, and
    /// finally refuses an existing final directory (a writer holding the
    /// process-local publication lock cannot race itself, so presence means
    /// the disk topology changed outside this transaction). Every failure
    /// removes the staging directory before propagating.
    fn stage_and_admit_block(
        &self,
        payload: &BlockPublicationPayload<'_>,
        performance_attribution: &mut PerformanceAttribution,
        staging_block_directory: &Path,
        final_block_directory: &Path,
    ) -> Result<StagedBlockFiles, AstroSsdPromptCacheDiskStoreError> {
        create_staging_directory(staging_block_directory)?;
        let staged_files = match self.stage_complete_block(
            payload,
            performance_attribution,
            staging_block_directory,
        ) {
            Ok(staged_files) => staged_files,
            Err(staging_error) => {
                remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent(
                    staging_block_directory,
                )?;
                return Err(staging_error);
            }
        };
        performance_attribution
            .measure_operation(
                PerformanceOperation::AstroSsdPromptCachePublicationSynchronizationWait,
                |_performance_attribution| synchronize_directory(staging_block_directory),
            )
            .map_err(|sync_error| {
                cleanup_staging_after_error(staging_block_directory, sync_error)
            })?;
        let mut protected_block_directory_paths =
            self.protected_ancestry_for_commit(payload.parent_block_key);
        protected_block_directory_paths.push(final_block_directory.to_path_buf());
        performance_attribution
            .measure_operation(
                PerformanceOperation::AstroSsdPromptCacheGlobalQuotaEviction,
                |_performance_attribution| {
                    // Boundary thinning happens in Tiers 2, 5, and 6 of global
                    // quota eviction with doubly-geometric landmark floors,
                    // avoiding eager parent unlink right after child rename.
                    self.enforce_global_astro_ssd_prompt_cache_quota_for_commit(
                        staged_files.total_size_bytes,
                        0,
                        &protected_block_directory_paths,
                        Some(staging_block_directory),
                    )
                },
            )
            .map_err(|quota_error| {
                cleanup_staging_after_error(staging_block_directory, quota_error)
            })?;
        if final_block_directory.exists() {
            remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent(
                staging_block_directory,
            )?;
            return Err(
                AstroSsdPromptCacheDiskStoreError::ExistingBlockTopologyMismatch {
                    block_hash: payload.block_key.block_hash(),
                },
            );
        }
        Ok(staged_files)
    }

    /// Atomically commits the staged block and publishes it to the index:
    /// the measured staging-to-final rename (with staging cleanup on failure),
    /// the blocks-directory synchronization, then index publication — which
    /// strictly follows durable filesystem publication so a lookup can never
    /// observe an indexed staging transaction.
    fn commit_and_publish_block(
        &self,
        payload: &BlockPublicationPayload<'_>,
        staging_block_directory: &Path,
        final_block_directory: &Path,
        staged_files: StagedBlockFiles,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        performance_attribution.measure_operation(
            PerformanceOperation::AstroSsdPromptCacheAtomicCommit,
            |_performance_attribution| {
                std::fs::rename(staging_block_directory, final_block_directory).map_err(|source| {
                    let _cleanup_result =
                        remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent(
                            staging_block_directory,
                        );
                    AstroSsdPromptCacheDiskStoreError::RenameTempFile {
                        temp_file_path: staging_block_directory.to_path_buf(),
                        block_file_path: final_block_directory.to_path_buf(),
                        source,
                    }
                })
            },
        )?;
        performance_attribution.measure_operation(
            PerformanceOperation::AstroSsdPromptCachePublicationSynchronizationWait,
            |_performance_attribution| synchronize_directory(&self.blocks_directory),
        )?;
        self.track_committed_block(
            payload.block_key,
            payload.parent_block_key,
            payload.is_pinned,
            final_block_directory,
            staged_files,
        );
        Ok(())
    }

    fn stage_complete_block(
        &self,
        payload: &BlockPublicationPayload<'_>,
        performance_attribution: &mut PerformanceAttribution,
        staging_block_directory: &Path,
    ) -> Result<StagedBlockFiles, AstroSsdPromptCacheDiskStoreError> {
        let block_token_count = payload.block_key.token_count();
        // State-kind presence comes from the immutable model contract. Empty
        // placeholder files are forbidden because they would make a block look
        // complete while carrying no restorable model state.
        let sequence_state_file = if self.model_contract.has_sequence_state() {
            let staged_sequence_state = save_direct_safetensors_file_with_name(
                staging_block_directory,
                SEQUENCE_STATE_FILE_NAME,
                payload.sequence_state_tensors,
                block_token_count,
                &self.model_contract,
                performance_attribution,
            )?;
            validate_staged_file_size(
                &staged_sequence_state,
                self.model_contract
                    .sequence_state_file_bytes_for_block_token_count(block_token_count)?,
            )?;
            Some(staged_sequence_state)
        } else {
            None
        };
        let boundary_state_file = if self.model_contract.has_boundary_state() {
            let staged_boundary_state = save_direct_safetensors_file_with_name(
                staging_block_directory,
                BOUNDARY_STATE_FILE_NAME,
                payload.boundary_state_tensors,
                block_token_count,
                &self.model_contract,
                performance_attribution,
            )?;
            validate_staged_file_size(
                &staged_boundary_state,
                self.model_contract
                    .boundary_state_file_bytes_for_block_token_count(block_token_count)?,
            )?;
            Some(staged_boundary_state)
        } else {
            None
        };
        AstroSsdPromptCacheBlockManifest::new_with_pin(
            payload.block_key,
            payload.parent_block_key,
            &self.model_contract,
            payload.is_pinned,
        )
        .write_to_staging_directory(staging_block_directory)?;
        let manifest_file_size_bytes =
            read_file_size_bytes(&staging_block_directory.join(BLOCK_MANIFEST_FILE_NAME))?;
        if manifest_file_size_bytes > self.model_contract.maximum_block_manifest_file_bytes() {
            return Err(AstroSsdPromptCacheDiskStoreError::SizeBoundExceeded {
                maximum_size_bytes: self.model_contract.maximum_block_manifest_file_bytes(),
                estimated_block_bytes: manifest_file_size_bytes,
            });
        }
        // Use actual written file sizes for quota admission. The contract's
        // exact-size checks above prove those bytes also match predicted geometry.
        let total_size_bytes = sequence_state_file
            .as_ref()
            .map_or(0, |staged_file| staged_file.file_size_bytes)
            .checked_add(
                boundary_state_file
                    .as_ref()
                    .map_or(0, |staged_file| staged_file.file_size_bytes),
            )
            .and_then(|state_size_bytes| state_size_bytes.checked_add(manifest_file_size_bytes))
            .ok_or_else(|| {
                AstroSsdPromptCacheDiskStoreError::GlobalAstroSsdPromptCacheSizeOverflow {
                    global_astro_ssd_prompt_cache_root_directory: staging_block_directory
                        .to_path_buf(),
                }
            })?;
        if total_size_bytes > self.global_astro_ssd_prompt_cache_maximum_size_bytes {
            return Err(AstroSsdPromptCacheDiskStoreError::SizeBoundExceeded {
                maximum_size_bytes: self.global_astro_ssd_prompt_cache_maximum_size_bytes,
                estimated_block_bytes: total_size_bytes,
            });
        }
        Ok(StagedBlockFiles {
            sequence_state_file,
            boundary_state_file,
            total_size_bytes,
        })
    }

    fn track_committed_block(
        &self,
        block_key: &AstroSsdPromptCacheBlockKey,
        parent_block_key: Option<&AstroSsdPromptCacheBlockKey>,
        is_pinned: bool,
        final_block_directory: &Path,
        staged_files: StagedBlockFiles,
    ) {
        self.lock_tracked_files().insert_block(
            block_key.block_hash(),
            TrackedAstroSsdPromptCacheBlock {
                block_directory_path: final_block_directory.to_path_buf(),
                block_index: block_key.block_index(),
                parent_block_hash: parent_block_key.map(AstroSsdPromptCacheBlockKey::block_hash),
                token_count: u32::try_from(block_key.token_count()).unwrap_or(u32::MAX),
                is_partial_tail: block_key.is_partial_tail(),
                lineage_anchor_digest: Some(block_key.lineage_anchor_digest()),
                is_pinned,
                sequence_state_file: staged_files.sequence_state_file.map(|staged_file| {
                    TrackedAstroSsdPromptCacheFile {
                        file_path: final_block_directory.join(SEQUENCE_STATE_FILE_NAME),
                        file_size_bytes: staged_file.file_size_bytes,
                    }
                }),
                boundary_state_file: staged_files.boundary_state_file.map(|staged_file| {
                    TrackedAstroSsdPromptCacheFile {
                        file_path: final_block_directory.join(BOUNDARY_STATE_FILE_NAME),
                        file_size_bytes: staged_file.file_size_bytes,
                    }
                }),
            },
        );
    }

    fn protected_ancestry_for_commit(
        &self,
        parent_block_key: Option<&AstroSsdPromptCacheBlockKey>,
    ) -> Vec<PathBuf> {
        parent_block_key.map_or_else(Vec::new, |parent_block_key| {
            self.lock_tracked_files()
                .protected_ancestry_directory_paths(parent_block_key.block_hash())
        })
    }
}

struct StagedBlockFiles {
    sequence_state_file: Option<StagedAstroSsdPromptCacheStateFile>,
    boundary_state_file: Option<StagedAstroSsdPromptCacheStateFile>,
    total_size_bytes: u64,
}

pub(in crate::astro_ssd_prompt_cache) fn create_staging_directory(
    staging_directory: &Path,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    std::fs::create_dir(staging_directory).map_err(|source| {
        AstroSsdPromptCacheDiskStoreError::CreateAstroSsdPromptCacheDirectory {
            astro_ssd_prompt_cache_directory: staging_directory.to_path_buf(),
            source,
        }
    })
}

pub(in crate::astro_ssd_prompt_cache) fn unique_staging_block_directory(
    blocks_directory: &Path,
    block_name: &str,
) -> PathBuf {
    let current_time_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    blocks_directory.join(format!(
        "{block_name}.staging-{}-{current_time_nanos}",
        std::process::id()
    ))
}

pub(in crate::astro_ssd_prompt_cache) fn cleanup_staging_after_error(
    staging_directory: &Path,
    original_error: AstroSsdPromptCacheDiskStoreError,
) -> AstroSsdPromptCacheDiskStoreError {
    // A cleanup failure wins because it leaves bytes that startup must recover
    // and may prevent the quota from being satisfied. Otherwise retain the
    // operation's original, more useful failure.
    remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent(staging_directory)
        .err()
        .unwrap_or(original_error)
}

pub(in crate::astro_ssd_prompt_cache) fn validate_staged_file_size(
    staged_file: &StagedAstroSsdPromptCacheStateFile,
    expected_file_size_bytes: u64,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    if staged_file.file_size_bytes == expected_file_size_bytes {
        return Ok(());
    }
    Err(AstroSsdPromptCacheDiskStoreError::WrittenFileSizeMismatch {
        file_path: staged_file.file_path.clone(),
        reported_size_bytes: expected_file_size_bytes,
        actual_size_bytes: staged_file.file_size_bytes,
    })
}
