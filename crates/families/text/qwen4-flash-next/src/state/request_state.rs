//! What one Flash-Next request remembers beyond its layers' attention and
//! recurrent state: the n-gram history and convolution window, and every
//! full-attention layer's indexer keys.
//!
//! It lives in the request decoder state's family slot, so it is
//! checkpointed and restored with the rest of the request whenever a prompt
//! chunk is retried, and it counts toward the request's memory.

use std::any::Any;
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::RequestDecoderStateStack;
use text_generation::decoder_state::family_decoder_state::FamilyDecoderState;
use text_generation::execution_error::TextExecutionError;

use super::super::ngram_table::{PendingNgramHostRead, PreparedNgramHostBuffers};
use super::super::sparse_attention_superblocks::{
    IndexerSuperblockPyramid, sync_indexer_superblock_pyramid,
};
use super::super::sparse_kv_offload::{OffloadedSparseKvSession, PrefillTailWarmupTracker};
use super::growing_sequence::GrowingSequence;
use super::persistence;
use crate::accelerators::FlashNextModelAcceleratorsExt as _;

/// Default `indexer_compress_ratio` used when a test constructs a minimal
/// `Qwen4ExpRequestState` without a full model configuration.
const DEFAULT_INDEXER_COMPRESS_RATIO: usize = 4;

/// Compact pre-round snapshot of an indexer layer's uncompleted tail buffer
/// (`[1, compress_ratio, d]` handle + valid count), used by `MtpHeadState` to
/// roll back a draft round without retaining raw keys for completed blocks.
pub struct IndexerTailSnapshot {
    pub tail_keys: MlxArray,
    pub tail_token_count: i32,
}

/// One full-attention layer's sparse-attention indexer memory.
///
/// Completed `compress_ratio`-token blocks are folded eagerly into
/// `block_keys`, leaving only the `0..compress_ratio` uncompleted tail raw keys
/// in the fixed-shape `tail_keys` buffer. Trimming completed raw keys cuts live
/// indexer memory by 5x (`320 -> 64 B/token/layer`) while updating `tail_keys`
/// in-place via `slice_update` keeps per-token `mlx_buffer_cache` usage flat.
pub struct IndexerLayerState {
    /// Normalized, rotated mean keys of every completed block,
    /// `[1, 1, complete_blocks, d]`, growing along axis 2 in 256-block steps.
    pub block_keys: GrowingSequence,
    /// Fixed-shape `[1, compress_ratio, d]` scratch buffer whose slots
    /// `0..tail_token_count` hold the raw keys of the unfinished final block.
    pub tail_keys: MlxArray,
    /// Number of valid raw tail keys currently stored in `tail_keys`
    /// (`0..compress_ratio`).
    pub tail_token_count: i32,
    /// Total tokens committed to this indexer layer
    /// (`block_keys.used_rows() * compress_ratio + tail_token_count`).
    pub total_token_count: i32,
    /// Full `[1, tail_before + forwarded_rows, d]` raw-key window kept only
    /// during a drafted verification forward so partial acceptance can recover
    /// the exact uncompleted tail for any `kept_row_count`. Cleared right after
    /// rewind and never kept across snapshots.
    pub last_drafted_tail_window: Option<MlxArray>,
    /// Incremental single-L2-ball super-block pyramid (`M = 32` blocks per
    /// super-block) over `block_keys` for convex branch-and-bound pruning past
    /// `16,384` blocks (`64K` tokens, issue #3575).
    pub superblock_pyramid: Option<IndexerSuperblockPyramid>,
}

impl IndexerLayerState {
    /// Allocates an empty indexer layer state with pre-allocated block capacity
    /// and a fixed-shape zeroed tail buffer.
    pub fn empty(
        runtime: &MlxRuntime,
        compress_ratio: i32,
        head_dimension: i32,
        dtype: MlxDtype,
    ) -> Result<Self, TextExecutionError> {
        let block_keys = GrowingSequence::empty(runtime, &[1, 1, 0, head_dimension], dtype, 2)?;
        let tail_keys = runtime.zeros(&[1, compress_ratio, head_dimension], dtype)?;
        Ok(Self {
            block_keys,
            tail_keys,
            tail_token_count: 0,
            total_token_count: 0,
            last_drafted_tail_window: None,
            superblock_pyramid: None,
        })
    }

    /// Constructs an indexer layer state from pre-built `block_keys` and `tail_keys`
    /// and synchronizes its completed 32-block super-block pyramid.
    pub fn with_synced_superblocks(
        runtime: &MlxRuntime,
        block_keys: GrowingSequence,
        tail_keys: MlxArray,
        tail_token_count: i32,
        total_token_count: i32,
    ) -> Result<Self, TextExecutionError> {
        let mut state = Self {
            block_keys,
            tail_keys,
            tail_token_count,
            total_token_count,
            last_drafted_tail_window: None,
            superblock_pyramid: None,
        };
        sync_indexer_superblock_pyramid(runtime, &mut state)?;
        Ok(state)
    }

    /// Truncates both `block_keys` and `superblock_pyramid` in place to
    /// `kept_complete_blocks`.
    pub fn truncate_to_complete_blocks(&mut self, kept_complete_blocks: i32) {
        self.block_keys.truncate_rows(kept_complete_blocks);
        if let Some(pyramid) = self.superblock_pyramid.as_mut() {
            pyramid.truncate_to_complete_blocks(kept_complete_blocks);
        }
    }

    /// Snapshots the fixed-shape tail buffer handle for O(1) rollback of an
    /// MTP drafting round.
    pub fn tail_snapshot(&self) -> Result<IndexerTailSnapshot, MlxRuntimeError> {
        Ok(IndexerTailSnapshot {
            tail_keys: self.tail_keys.retain()?,
            tail_token_count: self.tail_token_count,
        })
    }

    /// Rolls this indexer layer back to an exact pre-round checkpoint.
    pub fn restore_tail_snapshot(
        &mut self,
        kept_row_count: i32,
        compress_ratio: i32,
        snapshot: IndexerTailSnapshot,
    ) {
        self.truncate_to_complete_blocks(kept_row_count / compress_ratio.max(1));
        self.tail_keys = snapshot.tail_keys;
        self.tail_token_count = snapshot.tail_token_count;
        self.total_token_count = kept_row_count;
        self.last_drafted_tail_window = None;
    }

    /// Returns a deterministic `[1, compress_ratio, d]` tail tensor with slots
    /// `tail_token_count..compress_ratio` zeroed so persisted boundary files
    /// never depend on prior chunking history.
    pub fn zero_padded_tail_keys(&self, runtime: &MlxRuntime) -> Result<MlxArray, MlxRuntimeError> {
        let shape = self.tail_keys.shape();
        let compress_ratio = shape[1];
        let head_dimension = shape[2];
        if self.tail_token_count <= 0 {
            return Ok(runtime.zeros(&shape, self.tail_keys.dtype())?);
        }
        if self.tail_token_count >= compress_ratio {
            return Ok(self.tail_keys.retain()?);
        }
        let valid_tail = runtime.slice(
            &self.tail_keys,
            &[0, 0, 0],
            &[1, self.tail_token_count, head_dimension],
            &[1, 1, 1],
        )?;
        let zero_padding = runtime.zeros(
            &[1, compress_ratio - self.tail_token_count, head_dimension],
            self.tail_keys.dtype(),
        )?;
        Ok(runtime.concatenate_axis(&[&valid_tail, &zero_padding], 1)?)
    }

    fn retained(&self) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            block_keys: self.block_keys.retained()?,
            tail_keys: self.tail_keys.retain()?,
            tail_token_count: self.tail_token_count,
            total_token_count: self.total_token_count,
            last_drafted_tail_window: None,
            superblock_pyramid: self
                .superblock_pyramid
                .as_ref()
                .map(IndexerSuperblockPyramid::retained)
                .transpose()?,
        })
    }

    pub fn append_storage<'state>(&'state self, arrays: &mut Vec<&'state MlxArray>) {
        arrays.push(self.block_keys.storage());
        arrays.push(&self.tail_keys);
        if let Some(tail_window) = &self.last_drafted_tail_window {
            arrays.push(tail_window);
        }
        if let Some(pyramid) = &self.superblock_pyramid {
            pyramid.append_storage(arrays);
        }
    }
}

/// Flash-Next's per-request memory.
pub struct Qwen4ExpRequestState {
    /// The last tokens of history, which the next forward's first n-grams
    /// reach back into.
    pub ngram_context: Vec<u32>,
    /// The n-gram layer's last convolution inputs, `[1, window, lane width]`;
    /// `None` until the first forward.
    pub ngram_convolution_window: Option<MlxArray>,
    /// True only while building a drafted verification forward so
    /// `ngram_convolution` retains its full `[window_before, forwarded_rows]`
    /// input (for wide drafts) and `sparse_attention` retains its combined
    /// `[tail_before, forwarded_rows]` raw indexer keys until rewind completes.
    pub retain_drafted_inputs_for_rewind: bool,
    /// Full `[1, window_length + forwarded_row_count, lane_width]` convolution
    /// input kept only for a wide drafted verification forward until rewind
    /// slices out `[kept_row_count .. kept_row_count + window_length]` and
    /// drops it. Never kept across snapshots or ordinary forwards.
    pub last_drafted_convolution_input: Option<MlxArray>,
    /// Per decoder layer: the indexer's memory, on full-attention layers.
    pub indexer_by_layer: Vec<Option<IndexerLayerState>>,
    /// The token ids of the forward in progress, for the n-gram layer.
    pub forward_token_ids: Vec<u32>,
    /// Host-read n-gram buffers prefetched in the background while Layer 0 ran
    /// on the GPU during layer-major prefill; never checkpointed so a retry
    /// falls back cleanly to synchronous reads.
    pub prefetched_ngram_buffers: VecDeque<PreparedNgramHostBuffers>,
    /// In-flight split `issue` / `finish` n-gram read dispatched right before
    /// Layer 0 during decode, speculative verification, and chunked prefill so
    /// NVMe `pread` overlaps with Layer 0; never checkpointed across retries.
    pub pending_ngram_read: Option<PendingNgramHostRead>,
    /// Decoder layer index of the n-gram layer, used to name persisted
    /// `astro_ssd_prompt_cache` boundary tensors.
    pub ngram_layer_index: usize,
    /// Full-attention decoder layer indices whose sparse-attention indexer
    /// block keys persist in `astro_ssd_prompt_cache` sequence blocks and whose
    /// fixed-shape tail keys persist in boundary snapshots.
    pub full_attention_layer_indices: Vec<usize>,
    /// Optional active offloaded sparse `astro_decoder_state_cache` session
    /// (global cross-layer exact-LRU pool + 4 KiB `PagedKvStore`, Design 2).
    pub offloaded_sparse_kv: Option<Rc<RefCell<OffloadedSparseKvSession>>>,
    /// Optional prefill-tail Top-k warm-up tracker (`(tracker, total_prompt_tokens)`)
    /// recording the final 512 prompt tokens' selected blocks per sparse layer.
    pub prefill_tail_warmup: Option<(PrefillTailWarmupTracker, u32)>,
    /// Tokens summarized by one compressed indexer block (`indexer_compress_ratio`).
    pub indexer_compress_ratio: usize,
}

impl Qwen4ExpRequestState {
    #[must_use]
    pub fn new(layer_count: usize, ngram_context: Vec<u32>) -> Self {
        Self::with_persistence_geometry(
            layer_count,
            1,
            Vec::new(),
            DEFAULT_INDEXER_COMPRESS_RATIO,
            ngram_context,
        )
    }

    #[must_use]
    pub fn with_persistence_geometry(
        layer_count: usize,
        ngram_layer_index: usize,
        full_attention_layer_indices: Vec<usize>,
        indexer_compress_ratio: usize,
        ngram_context: Vec<u32>,
    ) -> Self {
        Self {
            ngram_context,
            ngram_convolution_window: None,
            retain_drafted_inputs_for_rewind: false,
            last_drafted_convolution_input: None,
            indexer_by_layer: empty_layer_slots(layer_count),
            forward_token_ids: Vec::new(),
            prefetched_ngram_buffers: VecDeque::new(),
            pending_ngram_read: None,
            ngram_layer_index,
            full_attention_layer_indices,
            offloaded_sparse_kv: None,
            prefill_tail_warmup: None,
            indexer_compress_ratio: indexer_compress_ratio.max(1),
        }
    }

    /// The installed state of `request_decoder_state`, installing a fresh
    /// one with the supplied persistence geometry on a request's first access.
    pub fn installed_with_geometry<'stack>(
        request_decoder_state: &'stack mut RequestDecoderStateStack,
        ngram_layer_index: usize,
        full_attention_layer_indices: Vec<usize>,
        indexer_compress_ratio: usize,
        initial_ngram_context: &[u32],
    ) -> Result<&'stack mut Self, TextExecutionError> {
        if request_decoder_state.family_state::<Self>().is_none() {
            let layer_count = request_decoder_state.layer_count();
            request_decoder_state.install_family_state(Box::new(Self::with_persistence_geometry(
                layer_count,
                ngram_layer_index,
                full_attention_layer_indices,
                indexer_compress_ratio,
                initial_ngram_context.to_vec(),
            )));
        }
        request_decoder_state
            .family_state_mut::<Self>()
            .ok_or(TextExecutionError::InvalidInput {
                description: "the request decoder state holds another family's state",
            })
    }
}

impl FamilyDecoderState for Qwen4ExpRequestState {
    fn payload_byte_count(&self) -> u64 {
        let window_bytes = self
            .ngram_convolution_window
            .as_ref()
            .map_or(0, MlxArray::byte_count)
            + self
                .last_drafted_convolution_input
                .as_ref()
                .map_or(0, MlxArray::byte_count);
        let mut indexer_storage = Vec::new();
        for indexer in self.indexer_by_layer.iter().flatten() {
            indexer.append_storage(&mut indexer_storage);
        }
        let mut key_bytes = 0_usize;
        for storage in indexer_storage {
            key_bytes += storage.byte_count();
        }
        let offloaded_bytes = self
            .offloaded_sparse_kv
            .as_ref()
            .and_then(|session_handle| session_handle.try_borrow().ok())
            .map_or(0, |session| session.payload_byte_count());
        u64::try_from(window_bytes + key_bytes)
            .unwrap_or(u64::MAX)
            .saturating_add(offloaded_bytes)
    }

    fn append_evaluation_arrays<'state>(&'state self, arrays: &mut Vec<&'state MlxArray>) {
        arrays.extend(&self.ngram_convolution_window);
        arrays.extend(&self.last_drafted_convolution_input);
        for indexer in self.indexer_by_layer.iter().flatten() {
            indexer.append_storage(arrays);
        }
    }

    fn snapshot(&self) -> Result<Box<dyn FamilyDecoderState>, MlxRuntimeError> {
        let mut indexer_by_layer = Vec::with_capacity(self.indexer_by_layer.len());
        for indexer in &self.indexer_by_layer {
            indexer_by_layer.push(
                indexer
                    .as_ref()
                    .map(IndexerLayerState::retained)
                    .transpose()?,
            );
        }
        Ok(Box::new(Self {
            ngram_context: self.ngram_context.clone(),
            ngram_convolution_window: self
                .ngram_convolution_window
                .as_ref()
                .map(MlxArray::retain)
                .transpose()?,
            retain_drafted_inputs_for_rewind: false,
            last_drafted_convolution_input: None,
            indexer_by_layer,
            forward_token_ids: self.forward_token_ids.clone(),
            prefetched_ngram_buffers: VecDeque::new(),
            pending_ngram_read: None,
            ngram_layer_index: self.ngram_layer_index,
            full_attention_layer_indices: self.full_attention_layer_indices.clone(),
            offloaded_sparse_kv: self.offloaded_sparse_kv.clone(),
            prefill_tail_warmup: self.prefill_tail_warmup.clone(),
            indexer_compress_ratio: self.indexer_compress_ratio,
        }))
    }

    fn astro_ssd_prompt_cache_sequence_tensors(
        &self,
        runtime: &MlxRuntime,
        block_start_tokens: usize,
        block_end_tokens: usize,
    ) -> Result<HashMap<String, MlxArray>, MlxRuntimeError> {
        persistence::extract_sequence_tensors(self, runtime, block_start_tokens, block_end_tokens)
    }

    fn astro_ssd_prompt_cache_boundary_tensors(
        &self,
        runtime: &MlxRuntime,
    ) -> Result<HashMap<String, MlxArray>, MlxRuntimeError> {
        persistence::extract_boundary_tensors(self, runtime)
    }

    fn restore_astro_ssd_prompt_cache_sequence(
        &mut self,
        runtime: &MlxRuntime,
        sequence_blocks: &[HashMap<String, MlxArray>],
        restored_token_count: usize,
    ) -> Result<(), MlxRuntimeError> {
        persistence::restore_sequence_tensors(self, runtime, sequence_blocks, restored_token_count)
    }

    fn absorb_astro_ssd_prompt_cache_boundary(
        &mut self,
        runtime: &MlxRuntime,
        boundary_tensors: &HashMap<String, MlxArray>,
    ) -> Result<(), MlxRuntimeError> {
        persistence::absorb_boundary_tensors(self, runtime, boundary_tensors)
    }

    fn capture_turn_checkpoint(
        &self,
    ) -> Result<
        Option<Box<dyn text_generation::decoder_state::family_decoder_state::FamilyTurnCheckpoint>>,
        MlxRuntimeError,
    > {
        super::turn_checkpoint::capture_qwen4_exp_turn_checkpoint(self)
    }

    fn restore_turn_checkpoint(
        &mut self,
        checkpoint: &dyn text_generation::decoder_state::family_decoder_state::FamilyTurnCheckpoint,
    ) -> Result<bool, MlxRuntimeError> {
        super::turn_checkpoint::restore_qwen4_exp_turn_checkpoint(self, checkpoint)
    }

    fn has_offloaded_sparse_kv_layer(&self, layer_index: usize) -> bool {
        self.offloaded_sparse_kv
            .as_ref()
            .and_then(|session_handle| session_handle.try_borrow().ok())
            .is_some_and(|session| session.has_offloaded_layer(layer_index as u16))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn empty_layer_slots(layer_count: usize) -> Vec<Option<IndexerLayerState>> {
    let mut slots = Vec::with_capacity(layer_count);
    slots.resize_with(layer_count, Option::default);
    slots
}

impl crate::state::model_base_ext::Qwen4ModelRef<'_> {
    /// The token history a fresh request starts its n-gram hashing from.
    #[must_use]
    pub fn initial_ngram_context(&self) -> Vec<u32> {
        self.ngram_table()
            .map(|ngram_table| ngram_table.hash_tables().initial_context())
            .unwrap_or_default()
    }
}

/// One layer's validated state and, for Flash-Next, the request's
/// Flash-Next state, borrowed together for one layer forward.
pub fn layer_and_qwen4_exp_state(
    request_decoder_state: &mut RequestDecoderStateStack,
    layer_index: usize,
) -> Result<
    (
        &mut crate::AstroDecoderStateCacheState,
        Option<&mut Qwen4ExpRequestState>,
    ),
    TextExecutionError,
> {
    let (layer_model_state, qwen4_exp_state) = request_decoder_state
        .layer_and_family_state_mut::<Qwen4ExpRequestState>(layer_index)
        .ok_or(TextExecutionError::InvalidRequestDecoderState {
            layer_index,
            description: "decoder layer entry is missing",
        })?;
    if !layer_model_state.tensors_are_allocated_consistently() {
        return Err(
            text_generation::execution_error::invalid_request_decoder_state(
                layer_index,
                "decoder layer tensors must be allocated together or absent together",
            ),
        );
    }
    Ok((layer_model_state, qwen4_exp_state))
}

impl crate::state::model_base_ext::Qwen4ModelRef<'_> {
    /// Installs or borrows this model's `Qwen4ExpRequestState` with the exact
    /// persistence geometry (n-gram layer index and full-attention layer
    /// indices) derived from `self.config`.
    pub fn installed_qwen4_exp_state<'stack>(
        &self,
        request_decoder_state: &'stack mut RequestDecoderStateStack,
    ) -> Result<&'stack mut Qwen4ExpRequestState, TextExecutionError> {
        let (ngram_layer_index, indexer_compress_ratio) = self
            .config
            .qwen4_exp_architecture()
            .map_or((1, DEFAULT_INDEXER_COMPRESS_RATIO), |architecture| {
                (
                    architecture.ngram_layer_index as usize,
                    architecture.indexer_compress_ratio as usize,
                )
            });
        let full_attention_layer_indices: Vec<usize> = (0..self.config.layer_count() as usize)
            .filter(|&layer_index| self.config.decoder_layer_is_full_attention(layer_index))
            .collect();
        let initial_context = self.initial_ngram_context();
        Qwen4ExpRequestState::installed_with_geometry(
            request_decoder_state,
            ngram_layer_index,
            full_attention_layer_indices,
            indexer_compress_ratio,
            &initial_context,
        )
    }

    /// Installs an empty `Qwen4ExpRequestState` before an
    /// `astro_ssd_prompt_cache` restore when this model is Qwen 4 / Flash-Next.
    pub fn install_empty_qwen4_exp_state_if_needed(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<(), TextExecutionError> {
        if self.config.qwen4_exp_architecture().is_some() {
            self.installed_qwen4_exp_state(request_decoder_state)?;
        }
        Ok(())
    }

    /// Records the token ids of the forward about to run, for the n-gram
    /// layer; installs the Flash-Next state on a request's first forward.
    /// Nothing to do for a Qwen 3.5 model.
    pub fn record_qwen4_exp_forward_tokens(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        token_ids: Vec<u32>,
    ) -> Result<(), TextExecutionError> {
        if self.config.qwen4_exp_architecture().is_none() {
            return Ok(());
        }
        self.installed_qwen4_exp_state(request_decoder_state)?
            .forward_token_ids = token_ids;
        Ok(())
    }

    /// The first decoder layer's input for `token_indices`: their
    /// embeddings, or for Flash-Next the lanes they start, after recording
    /// the tokens for its n-gram layer.
    pub fn embed_forward_tokens(
        &self,
        token_indices: &MlxArray,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<MlxArray, TextExecutionError> {
        self.embed_forward_tokens_with_host_ids(token_indices, None, request_decoder_state)
    }

    /// Like [`Self::embed_forward_tokens`], bypassing the GPU-to-host token-ID
    /// readback whenever `host_token_ids` are already known on the host
    /// (issue #3102).
    pub fn embed_forward_tokens_with_host_ids(
        &self,
        token_indices: &MlxArray,
        host_token_ids: Option<&[u32]>,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<MlxArray, TextExecutionError> {
        match host_token_ids {
            Some(token_ids) => {
                self.record_qwen4_exp_forward_tokens(request_decoder_state, token_ids.to_vec())?;
            }
            None => {
                self.record_qwen4_exp_forward_token_indices(request_decoder_state, token_indices)?;
            }
        }
        self.decoder_layer_input(
            self.context_free_token_meanings_with_host_ids(token_indices, host_token_ids)?,
        )
    }

    /// One layer's state and Flash-Next state for a forward over
    /// `token_ids`, recording the tokens first on a Flash-Next model; used
    /// where each layer runs over one span at a time.
    pub fn layer_states_for_tokens<'stack>(
        &self,
        request_decoder_state: &'stack mut RequestDecoderStateStack,
        layer_index: usize,
        token_ids: &[u32],
    ) -> Result<
        (
            &'stack mut crate::AstroDecoderStateCacheState,
            Option<&'stack mut Qwen4ExpRequestState>,
        ),
        TextExecutionError,
    > {
        if self.config.qwen4_exp_architecture().is_some() {
            self.record_qwen4_exp_forward_tokens(request_decoder_state, token_ids.to_vec())?;
        }
        layer_and_qwen4_exp_state(request_decoder_state, layer_index)
    }

    /// [`Self::record_qwen4_exp_forward_tokens`] for token indices still on
    /// the GPU: reads them back only when an n-gram table needs host token IDs;
    /// models without an n-gram table install state without any GPU sync.
    pub fn record_qwen4_exp_forward_token_indices(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        token_indices: &MlxArray,
    ) -> Result<(), TextExecutionError> {
        if self.config.qwen4_exp_architecture().is_none() {
            return Ok(());
        }
        if self.ngram_table().is_none() {
            let _ = self.installed_qwen4_exp_state(request_decoder_state)?;
            return Ok(());
        }
        self.runtime.evaluate_arrays(&[token_indices])?;
        let mut token_ids = Vec::new();
        for token_id in token_indices.to_vec_i32()? {
            token_ids.push(u32::try_from(token_id).map_err(|_| {
                TextExecutionError::InvalidInput {
                    description: "a token id is negative",
                }
            })?);
        }
        self.record_qwen4_exp_forward_tokens(request_decoder_state, token_ids)
    }
}
