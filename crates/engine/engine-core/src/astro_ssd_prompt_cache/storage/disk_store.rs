//! SSD-backed, architecture-neutral persistent decoder-state astro SSD prompt cache.
//!
//! Current-format state is published as complete atomic block directories with
//! manifest-bound ancestry and contract-derived sequence and boundary files.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::astro_ssd_prompt_cache::block_format_error::AstroSsdPromptCacheBlockError;
use crate::astro_ssd_prompt_cache::block_key::AstroSsdPromptCacheBlockKey;
use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use crate::astro_ssd_prompt_cache::disk_store_file::{
    AstroSsdPromptCacheFileKind, expected_tensor_names, open_without_following_symlinks,
    remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent, validate_current_file_header,
};
use crate::astro_ssd_prompt_cache::disk_store_global_quota::{
    prepare_astro_ssd_prompt_cache_directory_tree,
    remove_retired_speculative_prefill_astro_ssd_prompt_cache_directories,
};
use crate::astro_ssd_prompt_cache::disk_store_index::AstroSsdPromptCacheDiskStoreIndex;
use crate::astro_ssd_prompt_cache::disk_store_scan;
use crate::astro_ssd_prompt_cache::host_safetensors_reader::read_host_safetensors;
use crate::astro_ssd_prompt_cache::host_state_tensor::AstroSsdPromptCacheHostTensors;
use crate::astro_ssd_prompt_cache::model_contract::AstroSsdPromptCacheModelContract;
use crate::astro_ssd_prompt_cache::pending_publications::AstroSsdPromptCachePendingPublications;
use crate::astro_ssd_prompt_cache::startup_cleanup_evidence::AstroSsdPromptCacheStartupCleanupEvidence;
#[cfg(feature = "direct-mlx")]
use mlx_bridge::MlxArray;
#[cfg(feature = "direct-mlx")]
use runtime_integration::{MlxRuntime, PositionalFileReadMetrics};
#[cfg(feature = "direct-mlx")]
use std::collections::HashMap;
use std::fs::File;

const BLOCKS_DIRECTORY_NAME: &str = "blocks";
const VISUAL_EMBEDDINGS_DIRECTORY_NAME: &str = "visual_embeddings";

/// Valid enabled astro SSD prompt cache filesystem state for one active model under one global quota.
#[derive(Clone, Debug)]
pub struct AstroSsdPromptCacheDiskStoreConfig {
    active_model_astro_ssd_prompt_cache_directory: PathBuf,
    pub(in crate::astro_ssd_prompt_cache) global_astro_ssd_prompt_cache_root_directory: PathBuf,
    global_astro_ssd_prompt_cache_maximum_size_bytes: u64,
}

impl AstroSsdPromptCacheDiskStoreConfig {
    #[must_use]
    pub fn new(
        active_model_astro_ssd_prompt_cache_directory: PathBuf,
        global_astro_ssd_prompt_cache_root_directory: PathBuf,
        global_astro_ssd_prompt_cache_maximum_size_bytes: u64,
    ) -> Self {
        Self {
            active_model_astro_ssd_prompt_cache_directory,
            global_astro_ssd_prompt_cache_root_directory,
            global_astro_ssd_prompt_cache_maximum_size_bytes,
        }
    }

    /// Derives an isolated astro SSD prompt cache namespace while retaining the shared global quota.
    #[must_use]
    pub fn for_model(&self, model_id: &str, model_revision: &str) -> Self {
        Self::new(
            self.global_astro_ssd_prompt_cache_root_directory
                .join(model_id)
                .join(model_revision),
            self.global_astro_ssd_prompt_cache_root_directory.clone(),
            self.global_astro_ssd_prompt_cache_maximum_size_bytes,
        )
    }

    #[must_use]
    pub const fn global_astro_ssd_prompt_cache_maximum_size_bytes(&self) -> u64 {
        self.global_astro_ssd_prompt_cache_maximum_size_bytes
    }
}

/// Persistent, descriptor-backed astro SSD prompt cache for Qwen3.5-MoE astro SSD prompt cache files.
pub struct AstroSsdPromptCacheDiskStore {
    pub(in crate::astro_ssd_prompt_cache) active_model_astro_ssd_prompt_cache_directory: PathBuf,
    pub(in crate::astro_ssd_prompt_cache) blocks_directory: PathBuf,
    pub visual_embeddings_directory: PathBuf,
    pub global_astro_ssd_prompt_cache_root_directory: PathBuf,
    pub global_astro_ssd_prompt_cache_maximum_size_bytes: u64,
    pub global_astro_ssd_prompt_cache_total_size_bytes: AtomicU64,
    pub global_visual_embedding_total_size_bytes: AtomicU64,
    pub model_contract: AstroSsdPromptCacheModelContract,
    tracked_files: Mutex<AstroSsdPromptCacheDiskStoreIndex>,
    write_operations: Mutex<()>,
    pending_startup_cleanup_evidence: Mutex<Option<AstroSsdPromptCacheStartupCleanupEvidence>>,
    /// Blocks the background writer (`publication_queue`) still holds. Every
    /// reader below that answers "is this block stored" or loads one drains
    /// it first; the writer's own publish path uses none of them.
    pending_publications: Arc<AstroSsdPromptCachePendingPublications>,
}

impl AstroSsdPromptCacheDiskStore {
    /// Opens (or creates) the astro SSD prompt cache directory and scans current-format files.
    pub fn open(
        disk_store_config: AstroSsdPromptCacheDiskStoreConfig,
        model_contract: AstroSsdPromptCacheModelContract,
    ) -> Result<Self, AstroSsdPromptCacheDiskStoreError> {
        let astro_ssd_prompt_cache_directory =
            disk_store_config.active_model_astro_ssd_prompt_cache_directory;
        let global_astro_ssd_prompt_cache_root_directory =
            disk_store_config.global_astro_ssd_prompt_cache_root_directory;
        let global_astro_ssd_prompt_cache_maximum_size_bytes =
            disk_store_config.global_astro_ssd_prompt_cache_maximum_size_bytes;
        let blocks_directory = astro_ssd_prompt_cache_directory.join(BLOCKS_DIRECTORY_NAME);
        let visual_embeddings_directory =
            astro_ssd_prompt_cache_directory.join(VISUAL_EMBEDDINGS_DIRECTORY_NAME);
        let mut startup_cleanup_evidence = AstroSsdPromptCacheStartupCleanupEvidence::default();
        // Open order is a recovery protocol: establish trusted directories,
        // rebuild the active-model index from valid committed artifacts, remove
        // abandoned global transactions, then reconcile retention and quota.
        prepare_astro_ssd_prompt_cache_directory_tree(
            &global_astro_ssd_prompt_cache_root_directory,
            &astro_ssd_prompt_cache_directory,
            &[&blocks_directory, &visual_embeddings_directory],
        )?;
        remove_retired_speculative_prefill_astro_ssd_prompt_cache_directories(
            &astro_ssd_prompt_cache_directory,
            &mut startup_cleanup_evidence,
        )?;
        let mut tracked_files = AstroSsdPromptCacheDiskStoreIndex::default();
        disk_store_scan::scan_current_format_block_directories(
            &blocks_directory,
            &mut tracked_files,
            &model_contract,
            &mut startup_cleanup_evidence,
        )?;
        let disk_store = Self {
            active_model_astro_ssd_prompt_cache_directory: astro_ssd_prompt_cache_directory,
            blocks_directory,
            visual_embeddings_directory,
            global_astro_ssd_prompt_cache_root_directory,
            global_astro_ssd_prompt_cache_maximum_size_bytes,
            global_astro_ssd_prompt_cache_total_size_bytes: AtomicU64::new(0),
            global_visual_embedding_total_size_bytes: AtomicU64::new(0),
            model_contract,
            tracked_files: Mutex::new(tracked_files),
            write_operations: Mutex::new(()),
            pending_startup_cleanup_evidence: Mutex::new(startup_cleanup_evidence.into_non_empty()),
            pending_publications: Arc::new(AstroSsdPromptCachePendingPublications::new()),
        };
        // Stale bytes must disappear before quota considers deleting useful
        // content. Retention reconciliation then protects the validated active
        // chain while evicting unrelated content and completing crash cleanup.
        disk_store.remove_unconditionally_reclaimable_startup_artifacts()?;
        disk_store.reconcile_startup_retention_and_global_quota()?;
        Ok(disk_store)
    }

    pub fn model_contract_ref(&self) -> &AstroSsdPromptCacheModelContract {
        &self.model_contract
    }

    /// The count the background writer and this store's readers share.
    #[must_use]
    pub fn pending_publications(&self) -> Arc<AstroSsdPromptCachePendingPublications> {
        Arc::clone(&self.pending_publications)
    }

    /// Returns once every block queued for the background writer is on disk.
    pub fn wait_for_queued_publications(&self) {
        self.pending_publications.wait_until_drained();
    }

    pub fn sequence_state_block_count(&self) -> usize {
        self.wait_for_queued_publications();
        self.lock_tracked_files().sequence_state_block_count()
    }

    pub fn boundary_state_snapshot_count(&self) -> usize {
        self.wait_for_queued_publications();
        self.lock_tracked_files().boundary_state_snapshot_count()
    }

    pub fn visual_embedding_count(&self) -> usize {
        self.lock_tracked_files().visual_embedding_count()
    }

    /// Returns the tracked on-disk size of one sequence-state block file.
    #[must_use]
    pub fn sequence_state_block_file_size_bytes(&self, block_hash: &[u8; 32]) -> Option<u64> {
        self.wait_for_queued_publications();
        self.lock_tracked_files()
            .file(AstroSsdPromptCacheFileKind::SequenceStateBlock, block_hash)
            .map(|tracked_file| tracked_file.file_size_bytes)
    }

    /// Returns the tracked on-disk size of one recurrent-boundary snapshot file.
    #[must_use]
    pub fn recurrent_snapshot_file_size_bytes(&self, block_hash: &[u8; 32]) -> Option<u64> {
        self.wait_for_queued_publications();
        self.lock_tracked_files()
            .file(
                AstroSsdPromptCacheFileKind::BoundaryStateSnapshot,
                block_hash,
            )
            .map(|tracked_file| tracked_file.file_size_bytes)
    }

    pub fn has_kv_block(&self, block_hash: &[u8; 32]) -> bool {
        self.wait_for_queued_publications();
        self.tracked_file_still_exists(AstroSsdPromptCacheFileKind::SequenceStateBlock, block_hash)
    }

    pub fn has_recurrent_snapshot(&self, block_hash: &[u8; 32]) -> bool {
        self.wait_for_queued_publications();
        self.tracked_file_still_exists(
            AstroSsdPromptCacheFileKind::BoundaryStateSnapshot,
            block_hash,
        )
    }

    /// Returns distinct indexed partial-tail token counts `<= max_tail_tokens`
    /// under `(parent_block_hash, block_index)`, ordered longest-first.
    #[must_use]
    pub fn candidate_partial_tail_token_counts(
        &self,
        parent_block_hash: Option<[u8; 32]>,
        block_index: u32,
        max_tail_tokens: usize,
    ) -> Vec<usize> {
        self.wait_for_queued_publications();
        self.lock_tracked_files()
            .candidate_partial_tail_token_counts(parent_block_hash, block_index, max_tail_tokens)
    }

    pub fn has_visual_embedding(&self, visual_embedding_hash: &[u8; 32]) -> bool {
        self.tracked_file_still_exists(
            AstroSsdPromptCacheFileKind::VisualEmbedding,
            visual_embedding_hash,
        )
    }

    pub fn total_size_bytes(&self) -> u64 {
        self.global_astro_ssd_prompt_cache_total_size_bytes
            .load(Ordering::Relaxed)
    }

    pub fn visual_embedding_total_size_bytes(&self) -> u64 {
        self.global_visual_embedding_total_size_bytes
            .load(Ordering::Relaxed)
    }

    pub fn startup_cleanup_evidence(&self) -> Option<AstroSsdPromptCacheStartupCleanupEvidence> {
        *self.lock_startup_cleanup_evidence()
    }

    pub fn take_startup_cleanup_evidence(
        &self,
    ) -> Option<AstroSsdPromptCacheStartupCleanupEvidence> {
        self.lock_startup_cleanup_evidence().take()
    }

    pub fn record_startup_cleanup_evidence(
        &self,
        additional_evidence: AstroSsdPromptCacheStartupCleanupEvidence,
    ) {
        if additional_evidence.into_non_empty().is_none() {
            return;
        }
        let mut pending_evidence = self.lock_startup_cleanup_evidence();
        match pending_evidence.as_mut() {
            Some(existing_evidence) => existing_evidence.merge(additional_evidence),
            None => *pending_evidence = Some(additional_evidence),
        }
    }

    pub fn lock_tracked_files(&self) -> MutexGuard<'_, AstroSsdPromptCacheDiskStoreIndex> {
        self.tracked_files
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub fn lock_write_operations(&self) -> MutexGuard<'_, ()> {
        self.write_operations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_startup_cleanup_evidence(
        &self,
    ) -> MutexGuard<'_, Option<AstroSsdPromptCacheStartupCleanupEvidence>> {
        self.pending_startup_cleanup_evidence
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn tracked_file_still_exists(
        &self,
        astro_ssd_prompt_cache_file_kind: AstroSsdPromptCacheFileKind,
        astro_ssd_prompt_cache_file_hash: &[u8; 32],
    ) -> bool {
        let tracked_file_path = self
            .lock_tracked_files()
            .file(
                astro_ssd_prompt_cache_file_kind,
                astro_ssd_prompt_cache_file_hash,
            )
            .map(|tracked_file| tracked_file.file_path.clone());
        let Some(tracked_file_path) = tracked_file_path else {
            return false;
        };
        // `NotFound` is authoritative and updates telemetry immediately. Other
        // metadata errors are left for the actual load path to report with full
        // typed context rather than turning a permission fault into an astro SSD prompt cache miss.
        match std::fs::symlink_metadata(&tracked_file_path) {
            Ok(_) => true,
            Err(metadata_error) if metadata_error.kind() == std::io::ErrorKind::NotFound => {
                self.untrack_file_and_subtract_global_accounting(
                    astro_ssd_prompt_cache_file_kind,
                    *astro_ssd_prompt_cache_file_hash,
                );
                false
            }
            Err(_) => true,
        }
    }

    pub fn prepare_active_model_storage_directories(
        &self,
    ) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
        prepare_astro_ssd_prompt_cache_directory_tree(
            &self.global_astro_ssd_prompt_cache_root_directory,
            &self.active_model_astro_ssd_prompt_cache_directory,
            &[&self.blocks_directory, &self.visual_embeddings_directory],
        )
    }

    #[cfg(feature = "direct-mlx")]
    pub fn load_kv_block(
        &self,
        runtime: &MlxRuntime,
        astro_ssd_prompt_cache_block_key: &AstroSsdPromptCacheBlockKey,
        positional_file_read_metrics: Option<Arc<PositionalFileReadMetrics>>,
    ) -> Result<Option<HashMap<String, MlxArray>>, AstroSsdPromptCacheDiskStoreError> {
        self.load_file_kind(
            runtime,
            astro_ssd_prompt_cache_block_key,
            AstroSsdPromptCacheFileKind::SequenceStateBlock,
            positional_file_read_metrics,
        )
    }

    #[cfg(feature = "direct-mlx")]
    pub fn load_recurrent_snapshot(
        &self,
        runtime: &MlxRuntime,
        astro_ssd_prompt_cache_block_key: &AstroSsdPromptCacheBlockKey,
        positional_file_read_metrics: Option<Arc<PositionalFileReadMetrics>>,
    ) -> Result<Option<HashMap<String, MlxArray>>, AstroSsdPromptCacheDiskStoreError> {
        self.load_file_kind(
            runtime,
            astro_ssd_prompt_cache_block_key,
            AstroSsdPromptCacheFileKind::BoundaryStateSnapshot,
            positional_file_read_metrics,
        )
    }

    /// Loads one sequence-state block directly into host memory without MLX.
    pub fn load_kv_block_to_host(
        &self,
        astro_ssd_prompt_cache_block_key: &AstroSsdPromptCacheBlockKey,
    ) -> Result<Option<AstroSsdPromptCacheHostTensors>, AstroSsdPromptCacheDiskStoreError> {
        self.load_file_kind_to_host(
            astro_ssd_prompt_cache_block_key,
            AstroSsdPromptCacheFileKind::SequenceStateBlock,
        )
    }

    /// Loads one boundary-state snapshot directly into host memory without MLX.
    pub fn load_recurrent_snapshot_to_host(
        &self,
        astro_ssd_prompt_cache_block_key: &AstroSsdPromptCacheBlockKey,
    ) -> Result<Option<AstroSsdPromptCacheHostTensors>, AstroSsdPromptCacheDiskStoreError> {
        self.load_file_kind_to_host(
            astro_ssd_prompt_cache_block_key,
            AstroSsdPromptCacheFileKind::BoundaryStateSnapshot,
        )
    }

    fn load_file_kind_to_host(
        &self,
        astro_ssd_prompt_cache_block_key: &AstroSsdPromptCacheBlockKey,
        file_kind: AstroSsdPromptCacheFileKind,
    ) -> Result<Option<AstroSsdPromptCacheHostTensors>, AstroSsdPromptCacheDiskStoreError> {
        let Some((block_file, block_file_path)) =
            self.open_and_validate_block_file(astro_ssd_prompt_cache_block_key, file_kind)?
        else {
            return Ok(None);
        };
        let tensor_names = expected_tensor_names(file_kind, &self.model_contract);
        let tensors = read_host_safetensors(&block_file, &block_file_path, &tensor_names)?;
        Ok(Some(tensors))
    }

    #[cfg(feature = "direct-mlx")]
    fn load_file_kind(
        &self,
        runtime: &MlxRuntime,
        astro_ssd_prompt_cache_block_key: &AstroSsdPromptCacheBlockKey,
        file_kind: AstroSsdPromptCacheFileKind,
        positional_file_read_metrics: Option<Arc<PositionalFileReadMetrics>>,
    ) -> Result<Option<HashMap<String, MlxArray>>, AstroSsdPromptCacheDiskStoreError> {
        let Some((block_file, _block_file_path)) =
            self.open_and_validate_block_file(astro_ssd_prompt_cache_block_key, file_kind)?
        else {
            return Ok(None);
        };
        // Header validation happens before MLX maps payloads. This rejects wrong
        // model geometry and malformed offsets without allocating decoder arrays.
        let loaded_safetensors = runtime
            .load_safetensors(block_file, positional_file_read_metrics)
            .map_err(|source| AstroSsdPromptCacheDiskStoreError::LoadSafetensors { source })?;
        let mut tensors = HashMap::new();
        for tensor_name in expected_tensor_names(file_kind, &self.model_contract) {
            let tensor = loaded_safetensors
                .tensor(&tensor_name)
                .map_err(|source| AstroSsdPromptCacheDiskStoreError::LoadSafetensors { source })?;
            tensors.insert(tensor_name, tensor);
        }
        Ok(Some(tensors))
    }

    fn open_and_validate_block_file(
        &self,
        astro_ssd_prompt_cache_block_key: &AstroSsdPromptCacheBlockKey,
        file_kind: AstroSsdPromptCacheFileKind,
    ) -> Result<Option<(File, PathBuf)>, AstroSsdPromptCacheDiskStoreError> {
        // A block still queued for the background writer is not on disk yet.
        self.wait_for_queued_publications();
        // Clone the path while holding the short index lock, then perform disk
        // work unlocked so unrelated astro SSD prompt cache lookups are not serialized.
        let block_file_path = {
            let tracked_files = self.lock_tracked_files();
            let tracked_file =
                tracked_files.file(file_kind, &astro_ssd_prompt_cache_block_key.block_hash());
            let Some(tracked_file) = tracked_file else {
                return Ok(None);
            };
            tracked_file.file_path.clone()
        };
        let block_file = match open_without_following_symlinks(&block_file_path) {
            Ok(file) => file,
            Err(open_error) => {
                if open_error.kind() == std::io::ErrorKind::NotFound {
                    self.untrack_file_and_subtract_global_accounting(
                        file_kind,
                        astro_ssd_prompt_cache_block_key.block_hash(),
                    );
                }
                return Err(AstroSsdPromptCacheDiskStoreError::OpenBlockFile {
                    block_file_path,
                    source: open_error,
                });
            }
        };
        let header_validation = validate_current_file_header(
            file_kind,
            &block_file,
            &block_file_path,
            &self.model_contract,
        )
        .and_then(|stored_block_token_count| match stored_block_token_count {
            // Fail closed when the file's stored token count disagrees with the
            // key that addressed it: a partial tail must never be served for a
            // full-block key or the reverse. The comparison uses the key's
            // actual token count because staging stamps partial-tail files with
            // their real token count, not the contract's full block count.
            Some(stored_block_token_count)
                if stored_block_token_count != astro_ssd_prompt_cache_block_key.token_count() =>
            {
                Err(AstroSsdPromptCacheBlockError::BlockTokenCountMismatch {
                    actual_block_token_count: stored_block_token_count,
                    expected_block_token_count: astro_ssd_prompt_cache_block_key.token_count(),
                })
            }
            _ => Ok(()),
        });
        if let Err(validation_error) = header_validation {
            // Corrupt block: delete first (NotFound counts as already absent),
            // then untrack only after successful deletion. On any other
            // deletion failure, keep tracking and surface RemoveAstroSsdPromptCacheFile.
            remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent(&block_file_path)?;
            self.untrack_file_and_subtract_global_accounting(
                file_kind,
                astro_ssd_prompt_cache_block_key.block_hash(),
            );
            return Err(AstroSsdPromptCacheDiskStoreError::ValidateBlock {
                block_file_path,
                source: validation_error,
            });
        }
        Ok(Some((block_file, block_file_path)))
    }
}
