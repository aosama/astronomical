//! The drafter's per-layer context keys and values: the part of a request's
//! `astro_decoder_state_cache` that belongs to the DFlash2 drafter.
//!
//! Only context rows are kept: projections of the fused target taps for
//! tokens the target has already committed. The drafted block's own keys and
//! values are written after them for one pass and dropped, because the block
//! is redrafted every round. A sliding-window layer shows at most
//! `sliding_window - 1` context rows, so with the block's rows a query never
//! sees more than the window.
//!
//! The rows live in one slab a layer that grows in place, as the target's
//! own attention state does (`FullAttentionKeyValueState`). Joining the kept
//! rows and the block with two concatenations copied every kept row twice a
//! layer every round: with 4,096 kept rows that was about 1.7 ms of a draft
//! round on a 35B-A3B at a 16 GB limit (7.6 ms against 5.9 with 64 rows).
//! A sliding-window layer's slab is cut back to its window once it holds
//! twice that, one copy every few thousand rows.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::drafter_attention::DrafterAttentionMaskMemo;
use super::drafter_configuration::{DFlashDrafterConfiguration, DrafterLayerAttention};
use crate::astro_decoder_state_cache::FullAttentionKeyValueState;

/// Rows a slab grows by when it is full.
const SLAB_GROWTH_ROWS: i32 = 256;

/// Fixed-capacity circular KV buffer (`[1, H_kv, capacity, D]`, `#3576`) for
/// sliding-window drafter layers, eliminating `2x` window growth, `cut_back`
/// reallocations, and per-round window slice/concat copies.
pub struct DrafterRingKvBuffer {
    pub key_ring: MlxArray,
    pub value_ring: MlxArray,
    pub capacity: i32,
    pub filled_count: i32,
    pub write_cursor: i32,
}

/// One layer's kept context: keys already rotated to their absolute positions.
pub struct DrafterLayerContextState {
    /// `[1, key-value heads, capacity, head dimension]`; its offset is the
    /// count of kept rows (used on non-ring fallback geometries).
    slab: FullAttentionKeyValueState,
    /// Fixed-capacity circular KV ring (`#3576`) populated when `8:1` GQA Flash
    /// ring attention is active on this sliding-window layer.
    ring: Option<DrafterRingKvBuffer>,
    /// Rows a query sees at most; None shows every row.
    retained_row_limit: Option<i32>,
    /// Absolute position of the next context row.
    next_context_position: i32,
}

/// The keys and values one block attends to, and how many of their rows
/// are kept context; the rest are the block's own.
pub struct AttendedRows {
    pub keys: MlxArray,
    pub values: MlxArray,
    pub kept_row_count: i32,
}

impl DrafterLayerContextState {
    fn new(retained_row_limit: Option<i32>, next_context_position: i32) -> Self {
        Self {
            slab: FullAttentionKeyValueState::empty_with_validated_growth_tokens(SLAB_GROWTH_ROWS),
            ring: None,
            retained_row_limit,
            next_context_position,
        }
    }

    /// Bytes of the slab or circular ring holding this layer's kept keys and values.
    #[must_use]
    pub fn payload_byte_count(&self) -> u64 {
        let ring_bytes = self.ring.as_ref().map_or(0_u64, |ring| {
            (ring.key_ring.byte_count() as u64).saturating_add(ring.value_ring.byte_count() as u64)
        });
        self.slab.payload_byte_count().saturating_add(ring_bytes)
    }

    /// Appends `0..context_row_count` of `source_keys` / `source_values`
    /// (`[1, H_kv, total_rows, D]`) into the fixed-capacity circular ring buffer
    /// in place via `slice_update` (`#3576`), returning `&DrafterRingKvBuffer`.
    pub fn append_context_to_ring(
        &mut self,
        runtime: &MlxRuntime,
        source_keys: &MlxArray,
        source_values: &MlxArray,
        context_row_count: i32,
    ) -> Result<&DrafterRingKvBuffer, MlxRuntimeError> {
        let capacity =
            self.retained_row_limit
                .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
                    operation: "append drafter context to circular ring buffer",
                    description: "circular ring buffer requires a finite retained_row_limit"
                        .to_owned(),
                })?;
        self.next_context_position += context_row_count;
        let shape = source_keys.shape();
        let (kv_heads, head_dim, dtype) = (shape[1], shape[3], source_keys.dtype());
        let ring = match self.ring.take() {
            Some(existing) => existing,
            None => DrafterRingKvBuffer {
                key_ring: runtime.zeros(&[1, kv_heads, capacity, head_dim], dtype)?,
                value_ring: runtime.zeros(&[1, kv_heads, capacity, head_dim], dtype)?,
                capacity,
                filled_count: 0,
                write_cursor: 0,
            },
        };
        let updated =
            write_ring_span(runtime, ring, source_keys, source_values, context_row_count)?;
        Ok(self.ring.insert(updated))
    }

    pub fn retained_row_limit(&self) -> Option<i32> {
        self.retained_row_limit
    }

    pub fn next_context_position(&self) -> i32 {
        self.next_context_position
    }

    /// Read-only chronological view of this layer's kept context keys and
    /// values (`[1, H_kv, kept, D]`) without mutating the ring or slab, used
    /// by Semi-AR chained passes (Pass 1 and Pass 2).
    pub(super) fn unrolled_kept_kv(
        &self,
        runtime: &MlxRuntime,
    ) -> Result<Option<(MlxArray, MlxArray)>, MlxRuntimeError> {
        if let Some(ring) = self.ring.as_ref() {
            if ring.filled_count <= 0 {
                return Ok(None);
            }
            let keys = unroll_ring_only(runtime, &ring.key_ring, ring)?;
            let values = unroll_ring_only(runtime, &ring.value_ring, ring)?;
            return Ok(Some((keys, values)));
        }
        let kept = self.slab.offset_tokens();
        if kept <= 0 {
            return Ok(None);
        }
        let (Some(keys_slab), Some(values_slab)) =
            (self.slab.keys_state(), self.slab.values_state())
        else {
            return Ok(None);
        };
        let first_row = match self.retained_row_limit {
            Some(row_limit) => (kept - row_limit).max(0),
            None => 0,
        };
        Ok(Some((
            row_range(runtime, keys_slab, first_row, kept)?,
            row_range(runtime, values_slab, first_row, kept)?,
        )))
    }

    /// Skips context rows the window will never show, advancing the position
    /// past them, as the reference does before projecting anything.
    pub fn skip_rows_beyond_window(&mut self, incoming_row_count: i32) -> i32 {
        match self.retained_row_limit {
            Some(row_limit) if incoming_row_count > row_limit => {
                let skipped_row_count = incoming_row_count - row_limit;
                self.next_context_position += skipped_row_count;
                skipped_row_count
            }
            _ => 0,
        }
    }

    /// Keeps this round's rotated context rows, writes the block's rows after
    /// them for this pass only, and returns the rows a query may see: the
    /// latest kept rows up to the window, then the block's.
    pub fn attended_rows(
        &mut self,
        runtime: &MlxRuntime,
        context_rows: (&MlxArray, &MlxArray),
        block_rows: (&MlxArray, &MlxArray),
    ) -> Result<AttendedRows, MlxRuntimeError> {
        let (context_keys, context_values) = context_rows;
        let (block_keys, block_values) = block_rows;
        let context_row_count = context_keys.shape()[2];
        if context_row_count == 0 {
            return self.attended_rows_from_combined(runtime, block_keys, block_values, 0);
        }
        let combined_keys = runtime.concatenate_axis(&[context_keys, block_keys], 2)?;
        let combined_values = runtime.concatenate_axis(&[context_values, block_values], 2)?;
        self.attended_rows_from_combined(
            runtime,
            &combined_keys,
            &combined_values,
            context_row_count,
        )
    }

    /// Writes pre-concatenated `[context_rows | block_rows]` into the slab in a
    /// single `update_and_fetch` pass, then rewinds the slab offset so only
    /// `context_row_count` rows are kept for future rounds. Halves KV slab
    /// `SliceUpdate` copies on fused-KV drafters (5 layers x 2 instead of 4).
    pub fn attended_rows_from_combined(
        &mut self,
        runtime: &MlxRuntime,
        combined_keys: &MlxArray,
        combined_values: &MlxArray,
        context_row_count: i32,
    ) -> Result<AttendedRows, MlxRuntimeError> {
        if self.retained_row_limit.is_some_and(|limit| limit > 0) {
            return self.attended_rows_from_combined_via_ring(
                runtime,
                combined_keys,
                combined_values,
                context_row_count,
            );
        }
        self.next_context_position += context_row_count;
        self.cut_back_to_the_window(runtime)?;
        let kept_before = self.slab.offset_tokens();
        let (keys, values) =
            self.slab
                .update_and_fetch(runtime, combined_keys, combined_values, kept_before)?;
        let kept_row_count = kept_before + context_row_count;
        // The trailing block rows are transient and overwritten by the next round's context.
        self.slab.truncate_to_offset(kept_row_count)?;
        let first_shown_row = match self.retained_row_limit {
            Some(row_limit) => (kept_row_count - row_limit).max(0),
            None => 0,
        };
        Ok(AttendedRows {
            keys: rows_from(runtime, &keys, first_shown_row)?,
            values: rows_from(runtime, &values, first_shown_row)?,
            kept_row_count: kept_row_count - first_shown_row,
        })
    }

    /// Unconditional `[1, H_kv, W - 1, D]` circular ring storage for sliding-window
    /// drafter layers when falling back to composed masked SDPA (`#3590`),
    /// eliminating `2x`-window `FullAttentionKeyValueState` growth and `cut_back`
    /// reallocations across all drafter head dimensions and GQA ratios.
    fn attended_rows_from_combined_via_ring(
        &mut self,
        runtime: &MlxRuntime,
        combined_keys: &MlxArray,
        combined_values: &MlxArray,
        context_row_count: i32,
    ) -> Result<AttendedRows, MlxRuntimeError> {
        let block_keys = rows_from(runtime, combined_keys, context_row_count)?;
        let block_values = rows_from(runtime, combined_values, context_row_count)?;
        let ring = self.append_context_to_ring(
            runtime,
            combined_keys,
            combined_values,
            context_row_count,
        )?;
        if ring.filled_count == 0 {
            return Ok(AttendedRows {
                keys: block_keys,
                values: block_values,
                kept_row_count: 0,
            });
        }
        let keys = unroll_ring_with_block(runtime, &ring.key_ring, ring, &block_keys)?;
        let values = unroll_ring_with_block(runtime, &ring.value_ring, ring, &block_values)?;
        Ok(AttendedRows {
            keys,
            values,
            kept_row_count: ring.filled_count,
        })
    }

    /// Once a sliding-window layer keeps twice its window, keeps only the
    /// window's rows in a new slab.
    fn cut_back_to_the_window(&mut self, runtime: &MlxRuntime) -> Result<(), MlxRuntimeError> {
        let Some(row_limit) = self.retained_row_limit else {
            return Ok(());
        };
        let kept_row_count = self.slab.offset_tokens();
        let (Some(keys), Some(values)) = (self.slab.keys_state(), self.slab.values_state()) else {
            return Ok(());
        };
        if kept_row_count <= 2 * row_limit {
            return Ok(());
        }
        let first_row = kept_row_count - row_limit;
        let window_keys = row_range(runtime, keys, first_row, kept_row_count)?;
        let window_values = row_range(runtime, values, first_row, kept_row_count)?;
        let mut window_slab =
            FullAttentionKeyValueState::empty_with_validated_growth_tokens(SLAB_GROWTH_ROWS);
        window_slab.update_and_fetch(runtime, &window_keys, &window_values, 0)?;
        self.slab = window_slab;
        Ok(())
    }
}

fn write_ring_span(
    runtime: &MlxRuntime,
    mut ring: DrafterRingKvBuffer,
    source_keys: &MlxArray,
    source_values: &MlxArray,
    context_rows: i32,
) -> Result<DrafterRingKvBuffer, MlxRuntimeError> {
    if context_rows <= 0 {
        return Ok(ring);
    }
    let capacity = ring.capacity;
    let first_span = context_rows.min(capacity - ring.write_cursor);
    let second_span = context_rows - first_span;
    let first_k = row_range(runtime, source_keys, 0, first_span)?;
    let first_v = row_range(runtime, source_values, 0, first_span)?;
    let shape = ring.key_ring.shape();
    let cursor = ring.write_cursor;
    ring.key_ring = runtime.slice_update(
        &ring.key_ring,
        &first_k,
        &[0, 0, cursor, 0],
        &[1, shape[1], cursor + first_span, shape[3]],
        &[1, 1, 1, 1],
    )?;
    ring.value_ring = runtime.slice_update(
        &ring.value_ring,
        &first_v,
        &[0, 0, cursor, 0],
        &[1, shape[1], cursor + first_span, shape[3]],
        &[1, 1, 1, 1],
    )?;
    if second_span > 0 {
        let wrap_k = row_range(runtime, source_keys, first_span, context_rows)?;
        let wrap_v = row_range(runtime, source_values, first_span, context_rows)?;
        ring.key_ring = runtime.slice_update(
            &ring.key_ring,
            &wrap_k,
            &[0, 0, 0, 0],
            &[1, shape[1], second_span, shape[3]],
            &[1, 1, 1, 1],
        )?;
        ring.value_ring = runtime.slice_update(
            &ring.value_ring,
            &wrap_v,
            &[0, 0, 0, 0],
            &[1, shape[1], second_span, shape[3]],
            &[1, 1, 1, 1],
        )?;
    }
    ring.write_cursor = (cursor + context_rows) % capacity;
    ring.filled_count = capacity.min(ring.filled_count + context_rows);
    Ok(ring)
}

fn unroll_ring_only(
    runtime: &MlxRuntime,
    ring_tensor: &MlxArray,
    ring: &DrafterRingKvBuffer,
) -> Result<MlxArray, MlxRuntimeError> {
    if ring.filled_count < ring.capacity {
        return row_range(runtime, ring_tensor, 0, ring.filled_count);
    }
    if ring.write_cursor == 0 {
        return Ok(ring_tensor.retain()?);
    }
    let tail = row_range(runtime, ring_tensor, ring.write_cursor, ring.capacity)?;
    let head = row_range(runtime, ring_tensor, 0, ring.write_cursor)?;
    Ok(runtime.concatenate_axis(&[&tail, &head], 2)?)
}

fn unroll_ring_with_block(
    runtime: &MlxRuntime,
    ring_tensor: &MlxArray,
    ring: &DrafterRingKvBuffer,
    block_rows: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    if ring.filled_count < ring.capacity {
        let active_prefix = row_range(runtime, ring_tensor, 0, ring.filled_count)?;
        return Ok(runtime.concatenate_axis(&[&active_prefix, block_rows], 2)?);
    }
    if ring.write_cursor == 0 {
        return Ok(runtime.concatenate_axis(&[ring_tensor, block_rows], 2)?);
    }
    let tail = row_range(runtime, ring_tensor, ring.write_cursor, ring.capacity)?;
    let head = row_range(runtime, ring_tensor, 0, ring.write_cursor)?;
    Ok(runtime.concatenate_axis(&[&tail, &head, block_rows], 2)?)
}

/// `rows` `[1, heads, rows, dimension]` from `first_row` to the end.
fn rows_from(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    first_row: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    if first_row == 0 {
        return Ok(rows.retain()?);
    }
    row_range(runtime, rows, first_row, rows.shape()[2])
}

fn row_range(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    first_row: i32,
    end_row: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = rows.shape();
    Ok(runtime.slice(
        rows,
        &[0, 0, first_row, 0],
        &[shape[0], shape[1], end_row, shape[3]],
        &[1, 1, 1, 1],
    )?)
}

/// Every drafter layer's context state for one request.
pub struct DrafterContextStates {
    pub layers: Vec<DrafterLayerContextState>,
    pub(super) mask_memo: DrafterAttentionMaskMemo,
}

impl DrafterContextStates {
    /// Empty states whose first context row sits at `first_context_position`:
    /// 0 for a request drafted from its first token, or the prompt length minus
    /// the rows handed over when only the prompt's tail is passed in.
    pub fn new(configuration: &DFlashDrafterConfiguration, first_context_position: i32) -> Self {
        let mut layers = Vec::with_capacity(configuration.layer_attention.len());
        for layer_attention in &configuration.layer_attention {
            layers.push(DrafterLayerContextState::new(
                match layer_attention {
                    DrafterLayerAttention::SlidingWindow => {
                        configuration.sliding_window.map(|window| window - 1)
                    }
                    DrafterLayerAttention::Full => None,
                },
                first_context_position,
            ));
        }
        Self {
            layers,
            mask_memo: DrafterAttentionMaskMemo::new(),
        }
    }

    /// Bytes every layer's kept context holds, for the memory ledger: the
    /// rows are a request's stored state as much as the target's own
    /// attention state is (issue #2572).
    #[must_use]
    pub fn payload_byte_count(&self) -> u64 {
        self.layers
            .iter()
            .map(DrafterLayerContextState::payload_byte_count)
            .fold(self.mask_memo.payload_byte_count(), u64::saturating_add)
    }
}
