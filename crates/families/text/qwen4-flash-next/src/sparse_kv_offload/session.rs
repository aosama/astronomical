//! End-to-end offloaded sparse `astro_decoder_state_cache` session coordinating
//! `SparseKvPoolIndex`, `SparseKvPoolSlabs`, `PagedKvStore`, `PosixPreadPool`,
//! per-layer pinned tail slabs, and `PrefillTailWarmupTracker` (Design 2, #3076).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use engine_core::astro_decoder_state_cache::FullAttentionKeyValueState;
use engine_core::astro_decoder_state_cache::sparse_kv_pool::{
    LookaheadSparseReadRing, SparseKvBlockKey, SparseKvPoolIndex, SparseKvPoolSlabs,
    SparseKvPoolStats, SparseKvSlabLayout,
};
use engine_core::astro_ssd_prompt_cache::paged_kv_store::{
    PagedKvBlockId, PagedKvStore, PagedKvStoreHeader, align_up_to_storage_page,
};
use engine_core::async_storage_io::PosixPreadPool;
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use super::super::sparse_attention_paged_kernels::PAGED_SDPA_SKIP_PHYSICAL_SLOT;
pub use super::block_packing::OffloadedSparseKvConfig;
use super::block_packing::{
    dtype_element_bytes, extract_contiguous_block_payloads, pool_err_to_exec,
    slice_evaluated_tail_pair, store_err_to_exec,
};
use super::warmup::PrefillTailWarmupTracker;

/// Cumulative latency and transfer counters for offloaded sparse KV serving.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct OffloadedSparseKvSessionMetrics {
    pub layer_steps_executed: u64,
    pub ssd_miss_batches: u64,
    pub ssd_hydrated_blocks: u64,
    pub total_ssd_hydration_micros: u64,
    pub warmup_seeded_blocks: u64,
}

/// Per-step unfinished tail K/V window passed to `sparse_block_sdpa_paged`.
pub struct StepTailWindow {
    pub tail_key_slab: MlxArray,
    pub tail_value_slab: MlxArray,
    pub window_start_token: i32,
}

/// Ready-to-launch tensor arguments for `sparse_block_sdpa_paged`.
pub struct HydratedPagedSdpaInputs {
    pub kept_physical_slots: MlxArray,
    pub tail_counts: MlxArray,
    pub tail_offsets: MlxArray,
    pub miss_count: usize,
    pub unique_hit_count: usize,
    pub deduplicated_selection_count: usize,
}

/// Retained `[tail_before, forwarded_rows]` slab pair kept during a drafted
/// verification forward so rejected trailing rows can rewind the pinned tail.
pub(super) struct DraftedTailWindow {
    pub(super) combined_keys: MlxArray,
    pub(super) combined_values: MlxArray,
    pub(super) window_start_token: i32,
}

#[derive(Default)]
pub(super) struct LayerTailState {
    pub(super) tail_keys: Option<MlxArray>,
    pub(super) tail_values: Option<MlxArray>,
    pub(super) tail_len: i32,
    pub(super) total_tokens: i32,
    pub(super) last_drafted_tail_window: Option<DraftedTailWindow>,
}

/// Removes an ephemeral per-request `PagedKvStore` file on drop. Declared as
/// the last field of [`OffloadedSparseKvSession`] so `PagedKvStore` flushes
/// and closes its file descriptors first.
struct EphemeralStoreFileGuard(Option<PathBuf>);

impl Drop for EphemeralStoreFileGuard {
    fn drop(&mut self) {
        if let Some(store_path) = self.0.take() {
            let _ = std::fs::remove_file(&store_path);
        }
    }
}

/// Active offloaded sparse `astro_decoder_state_cache` session for one request.
pub struct OffloadedSparseKvSession {
    pub(super) config: OffloadedSparseKvConfig,
    pub(super) pool_index: SparseKvPoolIndex,
    pub(super) pool_slabs: SparseKvPoolSlabs,
    pub(super) paged_store: PagedKvStore,
    pub(super) reader: Arc<PosixPreadPool>,
    pub(super) request_generation: u64,
    pub(super) tail_by_layer: HashMap<u16, LayerTailState>,
    pub(super) lookahead_ring: LookaheadSparseReadRing,
    warmup_tracker: PrefillTailWarmupTracker,
    pub(super) metrics: OffloadedSparseKvSessionMetrics,
    // Must stay last so `paged_store` joins its flusher and closes fds first.
    ephemeral_store_guard: EphemeralStoreFileGuard,
}

impl OffloadedSparseKvSession {
    /// Allocates pre-sized unified-memory pool slabs and creates the companion
    /// 4 KiB-aligned `PagedKvStore` file at `store_path`.
    pub fn new(
        runtime: &MlxRuntime,
        config: OffloadedSparseKvConfig,
        store_path: impl AsRef<Path>,
        reader: Arc<PosixPreadPool>,
    ) -> Result<Self, TextExecutionError> {
        let key_width = config.key_slab_width()?;
        let value_width = config.value_slab_width()?;
        let slab_layout = if key_width == value_width {
            SparseKvSlabLayout::SeparateKeyValue {
                kv_heads: config.kv_heads,
                tokens_per_block: config.tokens_per_block,
                head_dim: key_width,
                dtype: config.dtype,
            }
        } else {
            SparseKvSlabLayout::AsymmetricKeyValue {
                kv_heads: config.kv_heads,
                tokens_per_block: config.tokens_per_block,
                key_width,
                value_width,
                dtype: config.dtype,
            }
        };
        let block_payload_bytes = slab_layout
            .block_payload_bytes()
            .map_err(pool_err_to_exec)?;
        let aligned_block_bytes = align_up_to_storage_page(block_payload_bytes).ok_or(
            TextExecutionError::InvalidInput {
                description: "sparse KV block payload size cannot be aligned to 4 KiB",
            },
        )?;
        let element_bytes = dtype_element_bytes(config.dtype)?;
        let header = PagedKvStoreHeader::new(
            block_payload_bytes as u32,
            aligned_block_bytes as u32,
            config.sparse_layer_count,
            config.kv_heads as u32,
            config.tokens_per_block as u32,
            config.head_dim as u32,
            element_bytes,
        )
        .map_err(store_err_to_exec)?
        .with_kv_format_id(config.kv_format.metal_format_id() as u32);
        let mut pool_index =
            SparseKvPoolIndex::new(config.pool_slot_count).map_err(pool_err_to_exec)?;
        let request_generation = pool_index.allocate_request_generation();
        let pool_slabs = SparseKvPoolSlabs::allocate(runtime, config.pool_slot_count, slab_layout)
            .map_err(pool_err_to_exec)?;
        let paged_store = PagedKvStore::create(store_path, header).map_err(store_err_to_exec)?;
        Ok(Self {
            config,
            pool_index,
            pool_slabs,
            paged_store,
            reader,
            request_generation,
            tail_by_layer: HashMap::new(),
            lookahead_ring: LookaheadSparseReadRing::new(0),
            warmup_tracker: PrefillTailWarmupTracker::with_default_window(),
            metrics: OffloadedSparseKvSessionMetrics::default(),
            ephemeral_store_guard: EphemeralStoreFileGuard(None),
        })
    }

    /// Configures automatic removal of the backing `PagedKvStore` file when
    /// this session drops (used by live serving's per-request offload files).
    #[must_use]
    pub fn with_remove_store_file_on_drop(mut self, remove_on_drop: bool) -> Self {
        self.ephemeral_store_guard = EphemeralStoreFileGuard(
            remove_on_drop.then(|| self.paged_store.file_path().to_path_buf()),
        );
        self
    }

    /// Configures the bounded `LookaheadSparseReadRing` depth (`0` = bypass).
    #[must_use]
    pub fn with_lookahead_layers(mut self, lookahead_layers: u8) -> Self {
        self.lookahead_ring.clear(&mut self.pool_index);
        self.lookahead_ring = LookaheadSparseReadRing::new(lookahead_layers);
        self
    }

    #[must_use]
    pub fn pool_stats(&self) -> SparseKvPoolStats {
        self.pool_index.stats()
    }

    #[must_use]
    pub const fn session_metrics(&self) -> OffloadedSparseKvSessionMetrics {
        self.metrics
    }

    #[must_use]
    pub fn warmup_tracker(&self) -> &PrefillTailWarmupTracker {
        &self.warmup_tracker
    }

    #[must_use]
    pub fn warmup_tracker_mut(&mut self) -> &mut PrefillTailWarmupTracker {
        &mut self.warmup_tracker
    }

    #[must_use]
    pub fn key_pool(&self) -> &MlxArray {
        self.pool_slabs.key_pool()
    }

    #[must_use]
    pub fn value_pool(&self) -> Option<&MlxArray> {
        self.pool_slabs.value_pool()
    }

    #[must_use]
    pub fn paged_store(&self) -> &PagedKvStore {
        &self.paged_store
    }

    #[must_use]
    pub fn has_offloaded_layer(&self, layer_index: u16) -> bool {
        self.tail_by_layer.contains_key(&layer_index)
    }

    /// Unified-memory bytes owned by the global sparse KV pool plus all
    /// per-layer pinned unfinished tail slabs under `astro_decoder_state_cache`.
    #[must_use]
    pub fn payload_byte_count(&self) -> u64 {
        let mut total_bytes = self.pool_slabs.payload_byte_count();
        for layer_tail in self.tail_by_layer.values() {
            if let Some(keys) = &layer_tail.tail_keys {
                total_bytes = total_bytes.saturating_add(keys.byte_count() as u64);
            }
            if let Some(values) = &layer_tail.tail_values {
                total_bytes = total_bytes.saturating_add(values.byte_count() as u64);
            }
        }
        total_bytes
    }

    /// Waits for all asynchronously queued cold-block flushes to reach SSD.
    pub fn flush_background_writes(&self) -> Result<(), TextExecutionError> {
        self.paged_store
            .flush_background_writes()
            .map_err(store_err_to_exec)
    }

    /// Offloads a prefilled `FullAttentionKeyValueState` into 4 KiB-aligned
    /// `PagedKvStore` blocks, releases the full-history MLX slabs immediately,
    /// retains only the `0..compress_ratio - 1` tail tokens, and warms the
    /// global pool with `warmup_blocks`.
    pub fn offload_layer_from_full_kv(
        &mut self,
        runtime: &MlxRuntime,
        layer_index: u16,
        full_kv_state: &mut FullAttentionKeyValueState,
        warmup_blocks: &[u32],
    ) -> Result<usize, TextExecutionError> {
        let total_tokens = full_kv_state.offset_tokens();
        let (Some(full_keys), Some(full_values)) =
            (full_kv_state.keys_state(), full_kv_state.values_state())
        else {
            return Ok(0);
        };
        let compress_ratio = self.config.tokens_per_block;
        let complete_block_count = total_tokens / compress_ratio;
        let complete_tokens = complete_block_count * compress_ratio;
        if complete_block_count > 0 {
            let block_payloads = extract_contiguous_block_payloads(
                runtime,
                full_keys,
                full_values,
                complete_block_count,
                self.config,
            )?;
            for (block_offset, payload) in block_payloads.into_iter().enumerate() {
                self.paged_store
                    .enqueue_block_flush(
                        PagedKvBlockId {
                            layer_index,
                            block_id: block_offset as u32,
                        },
                        payload,
                    )
                    .map_err(store_err_to_exec)?;
            }
        }
        let tail_len = total_tokens - complete_tokens;
        let (tail_keys, tail_values) = slice_evaluated_tail_pair(
            runtime,
            full_keys,
            full_values,
            complete_tokens,
            total_tokens,
            self.config,
        )?;
        self.tail_by_layer.insert(
            layer_index,
            LayerTailState {
                tail_keys,
                tail_values,
                tail_len,
                total_tokens,
                last_drafted_tail_window: None,
            },
        );
        full_kv_state.release_slabs_for_offload();
        if !warmup_blocks.is_empty() {
            self.seed_pool_from_warmup(runtime, layer_index, warmup_blocks)?;
        }
        Ok(complete_block_count as usize)
    }

    /// Hydrates `warmup_blocks` for `layer_index` from `PagedKvStore` into MRU
    /// of the global `SparseKvPool` before decode step 1.
    pub fn seed_pool_from_warmup(
        &mut self,
        runtime: &MlxRuntime,
        layer_index: u16,
        warmup_blocks: &[u32],
    ) -> Result<usize, TextExecutionError> {
        let mut fetches = Vec::new();
        for &block_id in warmup_blocks {
            let block_key = SparseKvBlockKey {
                request_generation: self.request_generation,
                layer_index,
                block_id,
            };
            let (slot_id, already_resident) = self
                .pool_index
                .admit_or_touch_block(block_key)
                .map_err(pool_err_to_exec)?;
            if !already_resident {
                fetches.push(
                    engine_core::astro_decoder_state_cache::sparse_kv_pool::ColdBlockFetch {
                        block_key,
                        physical_slot_id: slot_id,
                    },
                );
            }
        }
        if fetches.is_empty() {
            return Ok(0);
        }
        let pending = self
            .paged_store
            .issue_reads(self.reader.as_ref(), &fetches)
            .map_err(store_err_to_exec)?;
        let completed = self
            .paged_store
            .finish_reads(self.reader.as_ref(), pending)
            .map_err(store_err_to_exec)?;
        self.pool_slabs
            .install_completed_misses(runtime, completed.fetches(), &completed.payload_slices())
            .map_err(pool_err_to_exec)?;
        self.metrics.warmup_seeded_blocks += fetches.len() as u64;
        Ok(fetches.len())
    }

    /// Ingests newly computed K/V tokens (`[1, kv_heads, Q, head_dim]`) at
    /// `past_token_count`: flushes any newly completed blocks to `PagedKvStore`
    /// and admits them into `SparseKvPool`, updates the pinned per-layer tail,
    /// and returns the step's tail window for `sparse_block_sdpa_paged`.
    pub fn ingest_new_kv(
        &mut self,
        runtime: &MlxRuntime,
        layer_index: u16,
        past_token_count: i32,
        new_keys: &MlxArray,
        new_values: &MlxArray,
    ) -> Result<StepTailWindow, TextExecutionError> {
        self.ingest_new_kv_for_step(
            runtime,
            layer_index,
            past_token_count,
            new_keys,
            new_values,
            false,
        )
    }

    /// Like [`Self::ingest_new_kv`], optionally retaining the combined
    /// `[tail_before, forwarded_rows]` window so drafted verification rounds
    /// can rewind rejected trailing rows without losing the pinned tail.
    pub fn ingest_new_kv_for_step(
        &mut self,
        runtime: &MlxRuntime,
        layer_index: u16,
        past_token_count: i32,
        new_keys: &MlxArray,
        new_values: &MlxArray,
        retain_tail_for_rewind: bool,
    ) -> Result<StepTailWindow, TextExecutionError> {
        let compress_ratio = self.config.tokens_per_block;
        let token_count = new_keys.shape()[2];
        let layer_tail = self.tail_by_layer.entry(layer_index).or_default();
        let (combined_keys, combined_values) =
            match (&layer_tail.tail_keys, &layer_tail.tail_values) {
                (Some(prev_k), Some(prev_v)) if layer_tail.tail_len > 0 => (
                    runtime.concatenate_axis(&[prev_k, new_keys], 2)?,
                    runtime.concatenate_axis(&[prev_v, new_values], 2)?,
                ),
                _ => (new_keys.retain()?, new_values.retain()?),
            };
        let window_start_token = (past_token_count / compress_ratio) * compress_ratio;
        let combined_len = combined_keys.shape()[2];
        let new_complete_blocks = combined_len / compress_ratio;
        let first_new_block_id = (past_token_count / compress_ratio) as u32;
        if new_complete_blocks > 0 {
            self.admit_and_flush_new_blocks(
                runtime,
                layer_index,
                &combined_keys,
                &combined_values,
                new_complete_blocks,
                first_new_block_id,
            )?;
        }
        self.update_layer_tail(
            runtime,
            layer_index,
            &combined_keys,
            &combined_values,
            new_complete_blocks * compress_ratio,
            combined_len,
            past_token_count + token_count,
        )?;
        let drafted_window = if retain_tail_for_rewind {
            Some(DraftedTailWindow {
                combined_keys: combined_keys.retain()?,
                combined_values: combined_values.retain()?,
                window_start_token,
            })
        } else {
            None
        };
        if let Some(layer_tail) = self.tail_by_layer.get_mut(&layer_index) {
            layer_tail.last_drafted_tail_window = drafted_window;
        }
        Ok(StepTailWindow {
            tail_key_slab: combined_keys,
            tail_value_slab: combined_values,
            window_start_token,
        })
    }

    fn admit_and_flush_new_blocks(
        &mut self,
        runtime: &MlxRuntime,
        layer_index: u16,
        combined_keys: &MlxArray,
        combined_values: &MlxArray,
        new_complete_blocks: i32,
        first_new_block_id: u32,
    ) -> Result<(), TextExecutionError> {
        let block_payloads = extract_contiguous_block_payloads(
            runtime,
            combined_keys,
            combined_values,
            new_complete_blocks,
            self.config,
        )?;
        let mut admitted_fetches = Vec::with_capacity(block_payloads.len());
        let mut admitted_bytes = Vec::with_capacity(block_payloads.len());
        for (block_offset, payload) in block_payloads.into_iter().enumerate() {
            let block_id = first_new_block_id + block_offset as u32;
            let block_key = SparseKvBlockKey {
                request_generation: self.request_generation,
                layer_index,
                block_id,
            };
            let (slot_id, _) = self
                .pool_index
                .admit_or_touch_block(block_key)
                .map_err(pool_err_to_exec)?;
            self.paged_store
                .enqueue_block_flush(
                    PagedKvBlockId {
                        layer_index,
                        block_id,
                    },
                    payload.clone(),
                )
                .map_err(store_err_to_exec)?;
            admitted_fetches.push(
                engine_core::astro_decoder_state_cache::sparse_kv_pool::ColdBlockFetch {
                    block_key,
                    physical_slot_id: slot_id,
                },
            );
            admitted_bytes.push(payload);
        }
        let byte_slices: Vec<&[u8]> = admitted_bytes.iter().map(Vec::as_slice).collect();
        self.pool_slabs
            .install_completed_misses(runtime, &admitted_fetches, &byte_slices)
            .map_err(pool_err_to_exec)
    }

    #[allow(clippy::too_many_arguments)]
    fn update_layer_tail(
        &mut self,
        runtime: &MlxRuntime,
        layer_index: u16,
        combined_keys: &MlxArray,
        combined_values: &MlxArray,
        tail_slice_start: i32,
        combined_len: i32,
        total_tokens: i32,
    ) -> Result<(), TextExecutionError> {
        let remaining_tail_len = combined_len - tail_slice_start;
        let (next_tail_k, next_tail_v) = slice_evaluated_tail_pair(
            runtime,
            combined_keys,
            combined_values,
            tail_slice_start,
            combined_len,
            self.config,
        )?;
        let layer_tail = self.tail_by_layer.entry(layer_index).or_default();
        layer_tail.tail_keys = next_tail_k;
        layer_tail.tail_values = next_tail_v;
        layer_tail.tail_len = remaining_tail_len;
        layer_tail.total_tokens = total_tokens;
        Ok(())
    }

    /// Resolves logical `kept_blocks` (`[1, Q, KEPT]`) against the global
    /// cross-layer exact-LRU pool, hydrates any cold misses from 4 KiB-aligned
    /// `PagedKvStore` via `PosixPreadPool`, and returns ready GPU tensors for
    /// `sparse_block_sdpa_paged`.
    pub fn plan_and_hydrate_layer_step(
        &mut self,
        runtime: &MlxRuntime,
        layer_index: u16,
        kept_blocks: &MlxArray,
        query_ends: &MlxArray,
        complete_counts: &MlxArray,
        tail_window: &StepTailWindow,
    ) -> Result<HydratedPagedSdpaInputs, TextExecutionError> {
        let kept_shape = kept_blocks.shape();
        let query_count = kept_shape[1] as usize;
        let kept_per_row = kept_shape[2] as usize;
        let kept_i32 = runtime.astype(kept_blocks, MlxDtype::Int32)?;
        runtime.evaluate_arrays(&[&kept_i32, query_ends, complete_counts])?;
        let flat_kept = kept_i32.to_vec_i32()?;
        let ends_host = query_ends.to_vec_i32()?;
        let completes_host = complete_counts.to_vec_i32()?;

        let (physical_slot_table, misses, unique_hit_count, deduplicated_selection_count) = self
            .plan_slots_for_rows(
                layer_index,
                query_count,
                kept_per_row,
                &flat_kept,
                &completes_host,
            )?;

        let miss_count = misses.len();
        if !misses.is_empty() {
            let hydrate_start = Instant::now();
            let pending = self
                .paged_store
                .issue_reads(self.reader.as_ref(), &misses)
                .map_err(store_err_to_exec)?;
            let completed = self
                .paged_store
                .finish_reads(self.reader.as_ref(), pending)
                .map_err(store_err_to_exec)?;
            self.install_hydrated_misses_and_record(
                runtime,
                &completed,
                miss_count,
                hydrate_start,
            )?;
        }
        self.metrics.layer_steps_executed += 1;
        self.finalize_hydrated_sdpa_inputs(
            runtime,
            &ends_host,
            &completes_host,
            tail_window,
            super::rewind_and_lookahead::HydratedSlotSummary {
                physical_slot_table: &physical_slot_table,
                query_count,
                kept_per_row,
                miss_count,
                unique_hit_count,
                deduplicated_selection_count,
            },
        )
    }

    fn plan_slots_for_rows(
        &mut self,
        layer_index: u16,
        query_count: usize,
        kept_per_row: usize,
        flat_kept: &[i32],
        completes_host: &[i32],
    ) -> Result<
        (
            Vec<u32>,
            Vec<engine_core::astro_decoder_state_cache::sparse_kv_pool::ColdBlockFetch>,
            usize,
            usize,
        ),
        TextExecutionError,
    > {
        let mut has_masked_entry = false;
        let mut row_vecs: Vec<Vec<u32>> = Vec::with_capacity(query_count);
        for row_index in 0..query_count {
            let row_complete = completes_host[row_index];
            let mut row_blocks = Vec::with_capacity(kept_per_row);
            for kept_column_index in 0..kept_per_row {
                let raw_block = flat_kept[row_index * kept_per_row + kept_column_index];
                if raw_block < 0 || raw_block >= row_complete {
                    has_masked_entry = true;
                    row_blocks.push(PAGED_SDPA_SKIP_PHYSICAL_SLOT);
                } else {
                    row_blocks.push(raw_block as u32);
                }
            }
            row_vecs.push(row_blocks);
        }

        if !has_masked_entry {
            let row_slices: Vec<&[u32]> = row_vecs.iter().map(Vec::as_slice).collect();
            let planned = self
                .pool_index
                .access_layer_step(self.request_generation, layer_index, &row_slices, &[])
                .map_err(pool_err_to_exec)?;
            return Ok((
                planned.physical_slot_table,
                planned.misses,
                planned.unique_hit_count,
                planned.deduplicated_selection_count,
            ));
        }

        let mut valid_blocks = Vec::new();
        for row in &row_vecs {
            for &block_id in row {
                if block_id != PAGED_SDPA_SKIP_PHYSICAL_SLOT {
                    valid_blocks.push(block_id);
                }
            }
        }
        let planned = self
            .pool_index
            .access_layer_step(self.request_generation, layer_index, &[&valid_blocks], &[])
            .map_err(pool_err_to_exec)?;
        let mut block_to_slot = HashMap::with_capacity(valid_blocks.len());
        for (&block_id, &slot_id) in valid_blocks.iter().zip(planned.physical_slot_table.iter()) {
            block_to_slot.insert(block_id, slot_id);
        }
        let mut physical_slot_table = Vec::with_capacity(query_count * kept_per_row);
        for row in &row_vecs {
            for &block_id in row {
                if block_id == PAGED_SDPA_SKIP_PHYSICAL_SLOT {
                    physical_slot_table.push(PAGED_SDPA_SKIP_PHYSICAL_SLOT);
                } else {
                    physical_slot_table.push(block_to_slot[&block_id]);
                }
            }
        }
        Ok((
            physical_slot_table,
            planned.misses,
            planned.unique_hit_count,
            planned.deduplicated_selection_count,
        ))
    }
}
