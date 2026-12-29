//! Session owner for pure Apple Neural Engine `astro_ssd_prompt_cache`
//! lifecycle, prefix lookup, block-by-block SSD restore, telemetry, and clear.
//!
//! Shares the exact same `AstroSsdPromptCacheDiskStore`, quota manager,
//! block-key ancestry chain, partial-tail recovery, and background
//! `AstroSsdPromptCachePublicationQueue` as MLX engines while touching zero
//! MLX or GPU state. Prefill-time capture lives in `prompt_cache_capture`.

use std::sync::Arc;

use engine_core::astro_ssd_prompt_cache::counters::{
    AstroSsdPromptCacheCounters, build_astro_ssd_prompt_cache_stats_event,
};
use engine_core::astro_ssd_prompt_cache::host_state_tensor::{
    AstroSsdPromptCacheHostTensorElements, AstroSsdPromptCacheHostTensors,
};
use engine_core::astro_ssd_prompt_cache::publication_queue::{
    AstroSsdPromptCachePublicationQueue, MAXIMUM_QUEUED_PUBLICATION_PAYLOAD_BYTES,
};
use engine_core::astro_ssd_prompt_cache::quota_bounded_contract::resolve_quota_bounded_astro_ssd_prompt_cache_contract;
use engine_core::astro_ssd_prompt_cache::restore_support::{
    astro_ssd_prompt_cache_request_diagnostics, enumerate_restored_prefix_blocks,
    log_astro_ssd_prompt_cache_restore_hit, log_astro_ssd_prompt_cache_restore_miss,
    miss_reason_warrants_startup_cleanup_evidence, worker_startup_cleanup_evidence,
};
use engine_core::{
    AstroSsdPromptCacheBlockCausalInput, AstroSsdPromptCacheBlockKey, AstroSsdPromptCacheDiskStore,
    AstroSsdPromptCacheDiskStoreConfig, AstroSsdPromptCacheDiskStoreError,
    AstroSsdPromptCachePrefixLookup, AstroSsdPromptCachePrefixLookupResult, InferenceEngineError,
};
use ipc_protocol::{
    RequestId, WorkerAstroSsdPromptCacheRequestDiagnostics, WorkerEvent, WorkerPromptWorkReuse,
};
use model_discovery::families::bonsai_ane::BonsaiAneManifest;
use neural_engine::decoder_run::stateful_decoder_stack::StatefulDecoderStack;

use crate::bucket_preparation::run_error_to_fatal;
use crate::prompt_cache_layout::{
    BonsaiAneCacheLayoutBindings, build_cache_layout_bindings, plan_prefill_stop_positions,
    preferred_block_token_count,
};

/// Minimum virtual memory ceiling handed to `AstroSsdPromptCacheModelContract`
/// for pure-ANE models (which allocate zero GPU/MLX memory and stream ~22 MiB
/// host buffers per block).
const MINIMUM_HOST_PUBLICATION_CEILING_BYTES: u64 = 512 * 1_048_576;

/// Configuration passed from worker startup into `BonsaiAneInferenceExecution`
/// when `astro_ssd_prompt_cache` is enabled.
#[derive(Clone, Debug)]
pub struct BonsaiAnePromptCacheConfig {
    pub disk_store_config: AstroSsdPromptCacheDiskStoreConfig,
    pub model_id: String,
    pub model_revision: String,
    pub active_memory_limit_bytes: u64,
    pub configured_block_tokens: Option<u32>,
    pub common_prefix_stride_blocks: u32,
}

/// Per-request `astro_ssd_prompt_cache` tracking held inside an active ANE turn.
pub(crate) struct BonsaiAneRequestCacheState {
    pub restored_token_count: usize,
    pub block_token_count: usize,
    pub block_causal_inputs: Vec<AstroSsdPromptCacheBlockCausalInput>,
    pub last_complete_block_key: Option<AstroSsdPromptCacheBlockKey>,
    pub pinned_prefix_token_offsets: Vec<usize>,
    pub stop_positions: Vec<usize>,
    pub can_capture_blocks: bool,
    pub prompt_work_reuse: WorkerPromptWorkReuse,
    pub diagnostics: Option<WorkerAstroSsdPromptCacheRequestDiagnostics>,
}

/// Open `astro_ssd_prompt_cache` store and background writer owned by a loaded
/// pure-ANE model.
pub(crate) struct BonsaiAnePromptCacheSession {
    // Field declaration order is significant: `publication_queue` drops before
    // `disk_store` so any queued blocks finish flushing cleanly on model unload.
    pub(crate) publication_queue: Option<AstroSsdPromptCachePublicationQueue>,
    pub(crate) disk_store: Arc<AstroSsdPromptCacheDiskStore>,
    counters: AstroSsdPromptCacheCounters,
    pub(crate) bindings: BonsaiAneCacheLayoutBindings,
    global_maximum_size_bytes: u64,
}

enum RestoreFromDiskOutcome {
    Restored {
        last_complete_block_key: Option<AstroSsdPromptCacheBlockKey>,
    },
    FallbackToMiss,
}

enum HostBlockLoadOutcome {
    Loaded(AstroSsdPromptCacheHostTensors),
    TreatAsMiss(String),
}

impl BonsaiAnePromptCacheSession {
    /// Inspects the loaded `StatefulDecoderStack`, resolves the quota-bounded
    /// storage contract, opens the shared disk store, and starts the background
    /// publication writer thread.
    pub(crate) fn open(
        astro_ssd_prompt_cache_config: &BonsaiAnePromptCacheConfig,
        manifest: &BonsaiAneManifest,
        decoder_stack: &StatefulDecoderStack,
    ) -> Result<Self, InferenceEngineError> {
        let bindings = build_cache_layout_bindings(manifest, decoder_stack)?;
        let global_maximum_size_bytes = astro_ssd_prompt_cache_config
            .disk_store_config
            .global_astro_ssd_prompt_cache_maximum_size_bytes();
        let model_contract = resolve_ane_storage_contract(
            astro_ssd_prompt_cache_config,
            manifest,
            &bindings,
            global_maximum_size_bytes,
        )?;
        let block_token_count = model_contract.block_token_count();
        let disk_store = Arc::new(
            AstroSsdPromptCacheDiskStore::open(
                astro_ssd_prompt_cache_config.disk_store_config.clone(),
                model_contract,
            )
            .map_err(|error| InferenceEngineError::Fatal {
                reason: format!("failed to open ANE astro_ssd_prompt_cache store: {error}"),
            })?,
        );
        let publication_queue = start_background_publication_queue(&disk_store);
        tracing::info!(
            model_id = %astro_ssd_prompt_cache_config.model_id,
            block_token_count,
            sequence_state_block_count = disk_store.sequence_state_block_count(),
            boundary_state_snapshot_count = disk_store.boundary_state_snapshot_count(),
            total_size_bytes = disk_store.total_size_bytes(),
            maximum_size_bytes = global_maximum_size_bytes,
            "opened pure-ANE astro_ssd_prompt_cache"
        );
        Ok(Self {
            publication_queue,
            disk_store,
            counters: AstroSsdPromptCacheCounters::default(),
            bindings,
            global_maximum_size_bytes,
        })
    }

    #[must_use]
    pub(crate) fn block_token_count(&self) -> usize {
        self.disk_store.model_contract_ref().block_token_count()
    }

    /// Runs the O(1)-indexed prefix lookup before any buckets are compiled or
    /// any state tensors are read from SSD.
    #[must_use]
    pub(crate) fn lookup_prefix(
        &self,
        prompt_tokens: &[u32],
        block_causal_inputs: &[AstroSsdPromptCacheBlockCausalInput],
    ) -> AstroSsdPromptCachePrefixLookupResult {
        AstroSsdPromptCachePrefixLookup::for_prompt_with_indexed_partial_tail_recovery(
            self.disk_store.model_contract_ref(),
            prompt_tokens,
            block_causal_inputs,
            |parent_block_hash, block_index, max_tail_tokens| {
                self.disk_store.candidate_partial_tail_token_counts(
                    parent_block_hash,
                    block_index,
                    max_tail_tokens,
                )
            },
            |block_hash| self.disk_store.has_kv_block(block_hash),
            |block_hash| self.disk_store.has_recurrent_snapshot(block_hash),
        )
    }

    /// Applies `lookup_result` to `decoder_stack`, either restoring the matched
    /// prefix block-by-block from SSD into `MLState` or resetting cleanly for
    /// cold prefill. Concurrent file disappearance or header validation errors
    /// fall back safely to a cold miss.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_lookup_to_stack(
        &mut self,
        request_id: RequestId,
        prompt_tokens: &[u32],
        block_causal_inputs: Vec<AstroSsdPromptCacheBlockCausalInput>,
        pinned_prefix_token_offsets: Vec<usize>,
        lookup_result: &AstroSsdPromptCachePrefixLookupResult,
        target_context_tokens: usize,
        decoder_stack: &mut StatefulDecoderStack,
    ) -> Result<BonsaiAneRequestCacheState, InferenceEngineError> {
        let restored_token_count = lookup_result.restored_token_count();
        if restored_token_count == 0 {
            return self.finalize_miss(
                request_id,
                prompt_tokens.len(),
                block_causal_inputs,
                pinned_prefix_token_offsets,
                lookup_result.diagnostics(),
                target_context_tokens,
                decoder_stack,
            );
        }
        match self.restore_prefix_into_stack(
            prompt_tokens,
            &block_causal_inputs,
            lookup_result,
            target_context_tokens,
            decoder_stack,
        )? {
            RestoreFromDiskOutcome::Restored {
                last_complete_block_key,
            } => Ok(self.finalize_hit(
                request_id,
                prompt_tokens.len(),
                block_causal_inputs,
                pinned_prefix_token_offsets,
                lookup_result,
                last_complete_block_key,
            )),
            RestoreFromDiskOutcome::FallbackToMiss => self.finalize_miss(
                request_id,
                prompt_tokens.len(),
                block_causal_inputs,
                pinned_prefix_token_offsets,
                lookup_result.diagnostics(),
                target_context_tokens,
                decoder_stack,
            ),
        }
    }

    /// Builds the IPC statistics event reporting cumulative ANE hits, misses,
    /// tokens saved, block counts, and global storage usage.
    #[must_use]
    pub(crate) fn stats_event(&self) -> WorkerEvent {
        build_astro_ssd_prompt_cache_stats_event(
            &self.counters,
            u64::try_from(self.block_token_count()).unwrap_or(u64::MAX),
            u64::try_from(self.disk_store.sequence_state_block_count()).unwrap_or(u64::MAX),
            u64::try_from(self.disk_store.boundary_state_snapshot_count()).unwrap_or(u64::MAX),
            u64::try_from(self.disk_store.visual_embedding_count()).unwrap_or(u64::MAX),
            self.disk_store.total_size_bytes(),
            self.disk_store.visual_embedding_total_size_bytes(),
            self.global_maximum_size_bytes,
        )
    }

    /// Clears either this model's blocks or every model's blocks from the
    /// `astro_ssd_prompt_cache` directory and returns the IPC confirmation event.
    pub(crate) fn clear(
        &mut self,
        model_id: Option<&str>,
        clear_scope: ipc_protocol::AstroSsdPromptCacheClearScope,
    ) -> Result<WorkerEvent, InferenceEngineError> {
        let clear_outcome = self
            .disk_store
            .clear_astro_ssd_prompt_cache_with_scope(model_id, clear_scope)
            .map_err(|error| InferenceEngineError::Fatal {
                reason: format!("failed to clear ANE astro_ssd_prompt_cache: {error}"),
            })?;
        Ok(WorkerEvent::AstroSsdPromptCacheCleared {
            model_id: clear_outcome.model_id,
            blocks_removed: clear_outcome.blocks_removed,
            bytes_freed: clear_outcome.bytes_freed,
        })
    }

    /// Waits for any queued background writes to finish (used by macOS ANE
    /// tests to inspect durable state deterministically).
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn wait_for_queued_publications(&self) {
        self.disk_store.wait_for_queued_publications();
    }

    fn finalize_hit(
        &mut self,
        request_id: RequestId,
        prompt_len: usize,
        block_causal_inputs: Vec<AstroSsdPromptCacheBlockCausalInput>,
        pinned_prefix_token_offsets: Vec<usize>,
        lookup_result: &AstroSsdPromptCachePrefixLookupResult,
        last_complete_block_key: Option<AstroSsdPromptCacheBlockKey>,
    ) -> BonsaiAneRequestCacheState {
        let restored_token_count = lookup_result.restored_token_count();
        let block_token_count = self.block_token_count();
        self.counters
            .record_astro_ssd_prompt_cache_hit(restored_token_count);
        if lookup_result.restored_partial_tail_block_key().is_some() {
            self.counters.record_partial_tail_hit();
        }
        log_astro_ssd_prompt_cache_restore_hit(
            &request_id,
            prompt_len,
            restored_token_count,
            restored_token_count / block_token_count,
            lookup_result.restored_partial_tail_block_key(),
            lookup_result.diagnostics(),
            0,
        );
        let diagnostics = astro_ssd_prompt_cache_request_diagnostics(
            block_token_count,
            lookup_result.diagnostics(),
            restored_token_count,
            lookup_result
                .restored_partial_tail_block_key()
                .map(AstroSsdPromptCacheBlockKey::token_count),
        );
        BonsaiAneRequestCacheState::new(
            restored_token_count,
            prompt_len,
            block_token_count,
            block_causal_inputs,
            last_complete_block_key,
            pinned_prefix_token_offsets,
            diagnostics,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_miss(
        &mut self,
        request_id: RequestId,
        prompt_len: usize,
        block_causal_inputs: Vec<AstroSsdPromptCacheBlockCausalInput>,
        pinned_prefix_token_offsets: Vec<usize>,
        lookup_diagnostics: &engine_core::AstroSsdPromptCacheLookupDiagnostics,
        target_context_tokens: usize,
        decoder_stack: &mut StatefulDecoderStack,
    ) -> Result<BonsaiAneRequestCacheState, InferenceEngineError> {
        decoder_stack.restart().map_err(run_error_to_fatal)?;
        decoder_stack
            .prepare_for_target_context(target_context_tokens)
            .map_err(run_error_to_fatal)?;
        self.counters.record_astro_ssd_prompt_cache_miss();
        let startup_cleanup_evidence =
            if miss_reason_warrants_startup_cleanup_evidence(lookup_diagnostics) {
                self.disk_store
                    .take_startup_cleanup_evidence()
                    .map(worker_startup_cleanup_evidence)
            } else {
                None
            };
        log_astro_ssd_prompt_cache_restore_miss(
            &request_id,
            prompt_len,
            lookup_diagnostics,
            startup_cleanup_evidence.as_ref(),
        );
        let block_token_count = self.block_token_count();
        let mut diagnostics = astro_ssd_prompt_cache_request_diagnostics(
            block_token_count,
            lookup_diagnostics,
            0,
            None,
        );
        diagnostics.startup_cleanup_evidence = startup_cleanup_evidence;
        Ok(BonsaiAneRequestCacheState::new(
            0,
            prompt_len,
            block_token_count,
            block_causal_inputs,
            None,
            pinned_prefix_token_offsets,
            diagnostics,
        ))
    }

    fn restore_prefix_into_stack(
        &self,
        prompt_tokens: &[u32],
        block_causal_inputs: &[AstroSsdPromptCacheBlockCausalInput],
        lookup_result: &AstroSsdPromptCachePrefixLookupResult,
        target_context_tokens: usize,
        decoder_stack: &mut StatefulDecoderStack,
    ) -> Result<RestoreFromDiskOutcome, InferenceEngineError> {
        let restored_token_count = lookup_result.restored_token_count();
        let block_token_count = self.block_token_count();
        let complete_block_count = restored_token_count / block_token_count;
        let enumeration = enumerate_restored_prefix_blocks(
            &self.disk_store,
            prompt_tokens,
            block_causal_inputs,
            restored_token_count,
            lookup_result.restored_partial_tail_block_key(),
        )?;
        decoder_stack
            .begin_state_restore(restored_token_count, target_context_tokens)
            .map_err(run_error_to_fatal)?;
        if !self.restore_all_kv_blocks(
            decoder_stack,
            &enumeration.restored_astro_ssd_prompt_cache_block_keys,
            block_token_count,
        )? {
            return Ok(RestoreFromDiskOutcome::FallbackToMiss);
        }
        if !self.bindings.deltanet_layers.is_empty() {
            let Some(boundary_source_key) = enumeration
                .restored_astro_ssd_prompt_cache_block_keys
                .last()
            else {
                return abort_restore_to_miss(
                    decoder_stack,
                    "restored prefix had no boundary source key",
                );
            };
            if !self.restore_boundary_snapshot(decoder_stack, boundary_source_key)? {
                return Ok(RestoreFromDiskOutcome::FallbackToMiss);
            }
        }
        // Only complete blocks extend the capture-parent chain; partial tails
        // are leaf snapshots whose parent remains the preceding complete block.
        let last_complete_block_key = (complete_block_count > 0).then(|| {
            enumeration.restored_astro_ssd_prompt_cache_block_keys[complete_block_count - 1].clone()
        });
        Ok(RestoreFromDiskOutcome::Restored {
            last_complete_block_key,
        })
    }

    /// Streams one KV block at a time directly into `MLState` so peak host RAM
    /// stays O(1 block) (~12 MiB) even for 128K-token restores.
    fn restore_all_kv_blocks(
        &self,
        decoder_stack: &mut StatefulDecoderStack,
        block_keys: &[AstroSsdPromptCacheBlockKey],
        block_token_count: usize,
    ) -> Result<bool, InferenceEngineError> {
        for (block_index, block_key) in block_keys.iter().enumerate() {
            let block_start = block_index * block_token_count;
            let block_tokens = block_key.token_count();
            let restored = self.load_and_apply_host_artifact(
                decoder_stack,
                self.disk_store.load_kv_block_to_host(block_key),
                &format!("KV block {block_index}"),
                |session, stack, loaded_kv| {
                    session.write_kv_host_tensors_to_stack(
                        stack,
                        loaded_kv,
                        block_start,
                        block_tokens,
                    )
                },
            )?;
            if !restored {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn restore_boundary_snapshot(
        &self,
        decoder_stack: &mut StatefulDecoderStack,
        boundary_source_key: &AstroSsdPromptCacheBlockKey,
    ) -> Result<bool, InferenceEngineError> {
        self.load_and_apply_host_artifact(
            decoder_stack,
            self.disk_store
                .load_recurrent_snapshot_to_host(boundary_source_key),
            "boundary snapshot",
            Self::write_boundary_host_tensors_to_stack,
        )
    }

    fn load_and_apply_host_artifact(
        &self,
        decoder_stack: &mut StatefulDecoderStack,
        load_result: Result<
            Option<AstroSsdPromptCacheHostTensors>,
            AstroSsdPromptCacheDiskStoreError,
        >,
        artifact_label: &str,
        apply_tensors: impl FnOnce(
            &Self,
            &mut StatefulDecoderStack,
            &AstroSsdPromptCacheHostTensors,
        ) -> Result<(), InferenceEngineError>,
    ) -> Result<bool, InferenceEngineError> {
        let loaded_tensors = match classify_host_load(load_result, decoder_stack, artifact_label)? {
            HostBlockLoadOutcome::Loaded(tensors) => tensors,
            HostBlockLoadOutcome::TreatAsMiss(reason) => {
                abort_restore_to_miss(decoder_stack, &reason)?;
                return Ok(false);
            }
        };
        if let Err(error) = apply_tensors(self, decoder_stack, &loaded_tensors) {
            let _ = decoder_stack.restart();
            return Err(error);
        }
        Ok(true)
    }

    fn write_kv_host_tensors_to_stack(
        &self,
        decoder_stack: &mut StatefulDecoderStack,
        host_tensors: &AstroSsdPromptCacheHostTensors,
        token_start: usize,
        token_count: usize,
    ) -> Result<(), InferenceEngineError> {
        for attention_layer in &self.bindings.attention_layers {
            let fp16_values =
                require_fp16_tensor(host_tensors, &attention_layer.persistent_tensor_name)?;
            decoder_stack
                .write_restored_attention_kv_span(
                    attention_layer.chunk_index,
                    attention_layer.local_layer_index,
                    token_start,
                    token_count,
                    fp16_values,
                )
                .map_err(run_error_to_fatal)?;
        }
        Ok(())
    }

    fn write_boundary_host_tensors_to_stack(
        &self,
        decoder_stack: &mut StatefulDecoderStack,
        host_tensors: &AstroSsdPromptCacheHostTensors,
    ) -> Result<(), InferenceEngineError> {
        for deltanet_layer in &self.bindings.deltanet_layers {
            for (tensor_name, state_name) in [
                (
                    &deltanet_layer.conv_tensor_name,
                    &deltanet_layer.conv_state_name,
                ),
                (
                    &deltanet_layer.rec_tensor_name,
                    &deltanet_layer.rec_state_name,
                ),
            ] {
                let fp16_values = require_fp16_tensor(host_tensors, tensor_name)?;
                decoder_stack
                    .write_named_state_fp16(deltanet_layer.chunk_index, state_name, fp16_values)
                    .map_err(run_error_to_fatal)?;
            }
        }
        Ok(())
    }
}

impl BonsaiAneRequestCacheState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        restored_token_count: usize,
        prompt_len: usize,
        block_token_count: usize,
        block_causal_inputs: Vec<AstroSsdPromptCacheBlockCausalInput>,
        last_complete_block_key: Option<AstroSsdPromptCacheBlockKey>,
        pinned_prefix_token_offsets: Vec<usize>,
        diagnostics: WorkerAstroSsdPromptCacheRequestDiagnostics,
    ) -> Self {
        let stop_positions = plan_prefill_stop_positions(
            restored_token_count,
            prompt_len,
            Some(block_token_count),
            &pinned_prefix_token_offsets,
        );
        Self {
            restored_token_count,
            block_token_count,
            block_causal_inputs,
            last_complete_block_key,
            pinned_prefix_token_offsets,
            stop_positions,
            can_capture_blocks: true,
            prompt_work_reuse: WorkerPromptWorkReuse {
                target_eligible_token_count: u64::try_from(prompt_len).unwrap_or(u64::MAX),
                target_restored_token_count: u64::try_from(restored_token_count)
                    .unwrap_or(u64::MAX),
            },
            diagnostics: Some(diagnostics),
        }
    }
}

fn resolve_ane_storage_contract(
    astro_ssd_prompt_cache_config: &BonsaiAnePromptCacheConfig,
    manifest: &BonsaiAneManifest,
    bindings: &BonsaiAneCacheLayoutBindings,
    global_maximum_size_bytes: u64,
) -> Result<engine_core::AstroSsdPromptCacheModelContract, InferenceEngineError> {
    let preferred_block_tokens = preferred_block_token_count(
        manifest,
        &bindings.layout,
        astro_ssd_prompt_cache_config.configured_block_tokens,
    );
    let effective_ceiling = astro_ssd_prompt_cache_config
        .active_memory_limit_bytes
        .max(MINIMUM_HOST_PUBLICATION_CEILING_BYTES);
    let stride_blocks = astro_ssd_prompt_cache_config
        .common_prefix_stride_blocks
        .max(1);
    resolve_quota_bounded_astro_ssd_prompt_cache_contract(
        &astro_ssd_prompt_cache_config.model_id,
        &astro_ssd_prompt_cache_config.model_revision,
        bindings.layout.clone(),
        manifest.context_slots,
        effective_ceiling,
        global_maximum_size_bytes,
        preferred_block_tokens,
        stride_blocks,
    )
    .map_err(|error| InferenceEngineError::Fatal {
        reason: format!("failed to resolve ANE astro_ssd_prompt_cache model contract: {error}"),
    })
}

fn start_background_publication_queue(
    disk_store: &Arc<AstroSsdPromptCacheDiskStore>,
) -> Option<AstroSsdPromptCachePublicationQueue> {
    match AstroSsdPromptCachePublicationQueue::start(
        Arc::clone(disk_store),
        MAXIMUM_QUEUED_PUBLICATION_PAYLOAD_BYTES,
    ) {
        Ok(queue) => Some(queue),
        Err(spawn_error) => {
            tracing::warn!(
                %spawn_error,
                "failed to spawn ANE astro_ssd_prompt_cache background writer; falling back to synchronous publication"
            );
            None
        }
    }
}

fn classify_host_load(
    load_result: Result<Option<AstroSsdPromptCacheHostTensors>, AstroSsdPromptCacheDiskStoreError>,
    decoder_stack: &mut StatefulDecoderStack,
    artifact_label: &str,
) -> Result<HostBlockLoadOutcome, InferenceEngineError> {
    match load_result {
        Ok(Some(tensors)) => Ok(HostBlockLoadOutcome::Loaded(tensors)),
        Ok(None) => Ok(HostBlockLoadOutcome::TreatAsMiss(format!(
            "{artifact_label} vanished before read"
        ))),
        Err(error) if error.is_treatable_as_astro_ssd_prompt_cache_miss() => {
            Ok(HostBlockLoadOutcome::TreatAsMiss(error.to_string()))
        }
        Err(error) => {
            let _ = decoder_stack.restart();
            Err(InferenceEngineError::Fatal {
                reason: format!(
                    "failed to load ANE astro_ssd_prompt_cache {artifact_label}: {error}"
                ),
            })
        }
    }
}

fn require_fp16_tensor<'a>(
    host_tensors: &'a AstroSsdPromptCacheHostTensors,
    tensor_name: &str,
) -> Result<&'a [u16], InferenceEngineError> {
    let Some(host_tensor) = host_tensors.get(tensor_name) else {
        return Err(InferenceEngineError::Fatal {
            reason: format!("restored ANE astro_ssd_prompt_cache block is missing {tensor_name:?}"),
        });
    };
    match &host_tensor.elements {
        AstroSsdPromptCacheHostTensorElements::SixteenBit(fp16_elements) => {
            Ok(fp16_elements.as_slice())
        }
        _ => Err(InferenceEngineError::Fatal {
            reason: format!(
                "restored ANE astro_ssd_prompt_cache tensor {tensor_name:?} is not 16-bit"
            ),
        }),
    }
}

fn abort_restore_to_miss(
    decoder_stack: &mut StatefulDecoderStack,
    reason: &str,
) -> Result<RestoreFromDiskOutcome, InferenceEngineError> {
    tracing::warn!(
        reason,
        "ANE astro_ssd_prompt_cache restore encountered missing or invalid block; falling back to cold prefill"
    );
    decoder_stack.restart().map_err(run_error_to_fatal)?;
    Ok(RestoreFromDiskOutcome::FallbackToMiss)
}

#[cfg(test)]
#[path = "prompt_cache_session_tests.rs"]
mod tests;
