//! One memory slot: the keys and values one run of a layer attends over,
//! and the rows its four short convolutions look back on.

use engine_core::{ConvolutionState, FullAttentionKeyValueState, RotatingKeyValueState};
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::key_positions::{consecutive_positions, key_positions};
use super::ring_slab_ops::{slice_contiguous_sequence_range, write_ring_prefix};

mod slot_persistence;
use crate::network::forward_error;
use crate::pack::{AttentionSpan, PackDescription};

/// Which of a slot's four convolutions is reading.
#[derive(Clone, Copy)]
pub(crate) enum ConvolutionWindow {
    Key = 0,
    Value = 1,
    PostAttention = 2,
    PostExpert = 3,
}

/// The keys and values attention reads after a run appended its own, with
/// the absolute position of every query and every key.
pub(crate) struct AttentionView {
    pub(crate) keys: MlxArray,
    pub(crate) values: MlxArray,
    /// Optional row-contiguous backing slabs `[1, kv_heads, capacity, head_dim]`
    /// (`capacity >= key_positions.shape()[0]`) so fused Metal SDPA reads active
    /// keys without triggering hidden MLX `g2_copy` dispatches on sliced views.
    pub(crate) keys_slab: Option<MlxArray>,
    pub(crate) values_slab: Option<MlxArray>,
    /// `[query_count]`, float32.
    pub(crate) query_positions: MlxArray,
    /// `[key_count]`, float32.
    pub(crate) key_positions: MlxArray,
}

impl AttentionView {
    pub(crate) fn contiguous_keys(&self) -> &MlxArray {
        self.keys_slab.as_ref().unwrap_or(&self.keys)
    }

    pub(crate) fn contiguous_values(&self) -> &MlxArray {
        self.values_slab.as_ref().unwrap_or(&self.values)
    }
}

/// Updated KV views returned by [`SlotMemory::update_keys_and_values`].
struct UpdatedSlotKv {
    keys: MlxArray,
    values: MlxArray,
    keys_slab: Option<MlxArray>,
    values_slab: Option<MlxArray>,
    rotated_write_slot: Option<i32>,
}

/// A slot's keys and values: every token's for whole-context attention,
/// the last window's for sliding attention.
enum SlotKeysAndValues {
    WholeContext(FullAttentionKeyValueState),
    SlidingWindow(RotatingKeyValueState),
}

/// The widths of one slot's stored rows.
#[derive(Clone, Copy)]
pub(crate) struct SlotShape {
    sliding_window_tokens: i32,
    convolution_kernel_tokens: i32,
    key_value_width: i32,
    hidden_size: i32,
    /// Tokens a whole-context key or value slab gains at a time.
    whole_context_growth_tokens: i32,
}

impl SlotShape {
    pub(super) fn of(description: &PackDescription, whole_context_growth_tokens: i32) -> Self {
        Self {
            whole_context_growth_tokens,
            sliding_window_tokens: description.attention.sliding_window_tokens,
            convolution_kernel_tokens: description.convolution_kernel_tokens,
            key_value_width: description.attention.key_value_width(),
            hidden_size: description.hidden_size,
        }
    }

    /// The row width each of the four convolutions reads, in window order.
    fn convolution_widths(self) -> [i32; 4] {
        [
            self.key_value_width,
            self.key_value_width,
            self.hidden_size,
            self.hidden_size,
        ]
    }
}

/// Deferred ring-buffer update captured during a full-window sliding verify
/// pass so `commit_linear_verify` writes only the accepted prefix `[0..kept]`
/// in place instead of reordering and copying the entire 1,024-token window.
struct SlidingRingAppend {
    new_keys: MlxArray,
    new_values: MlxArray,
    pre_ring_write_index: i32,
}

/// Transient rewind buffers recorded during a linear-chain speculative verify
/// pass of `verified_token_count` rows so `commit_linear_verify` can roll
/// sliding KV and all four short-convolution windows back to any kept prefix
/// `1..=verified_token_count` without re-running the layer.
pub(crate) struct SlotVerifyCommit {
    pre_position: i32,
    verified_token_count: i32,
    sliding_chronological_kv: Option<(MlxArray, MlxArray)>,
    sliding_ring_append: Option<SlidingRingAppend>,
    convolution_windows: [Option<MlxArray>; 4],
}

impl SlotVerifyCommit {
    pub(crate) fn append_arrays<'state>(&'state self, arrays: &mut Vec<&'state MlxArray>) {
        if let Some((keys, values)) = &self.sliding_chronological_kv {
            arrays.push(keys);
            arrays.push(values);
        }
        if let Some(ring_append) = &self.sliding_ring_append {
            arrays.push(&ring_append.new_keys);
            arrays.push(&ring_append.new_values);
        }
        for window in self.convolution_windows.iter().flatten() {
            arrays.push(window);
        }
    }
}

/// One memory slot: what one run of one layer keeps between tokens.
pub(crate) struct SlotMemory {
    keys_and_values: SlotKeysAndValues,
    convolution_windows: [ConvolutionState; 4],
    attention_span: AttentionSpan,
    shape: SlotShape,
    verify_recorder: Option<SlotVerifyCommit>,
}

impl SlotMemory {
    pub(super) fn empty(
        attention_span: AttentionSpan,
        shape: SlotShape,
    ) -> Result<Self, MlxRuntimeError> {
        let keys_and_values = match attention_span {
            AttentionSpan::SlidingWindow => SlotKeysAndValues::SlidingWindow(
                RotatingKeyValueState::empty(shape.sliding_window_tokens)?,
            ),
            AttentionSpan::WholeContext => SlotKeysAndValues::WholeContext(
                FullAttentionKeyValueState::empty_with_validated_growth_tokens(
                    shape.whole_context_growth_tokens,
                ),
            ),
        };
        let kernel_tokens = shape.convolution_kernel_tokens;
        let convolution_windows = shape
            .convolution_widths()
            .map(|width| ConvolutionState::empty_with_shape(kernel_tokens, width));
        Ok(Self {
            keys_and_values,
            convolution_windows,
            attention_span,
            shape,
            verify_recorder: None,
        })
    }

    /// Starts recording transient rewind buffers for one linear-chain
    /// speculative verify pass.
    pub(crate) fn begin_linear_verify(&mut self) {
        self.verify_recorder = Some(SlotVerifyCommit {
            pre_position: self.next_position(),
            verified_token_count: 0,
            sliding_chronological_kv: None,
            sliding_ring_append: None,
            convolution_windows: [None, None, None, None],
        });
    }

    /// Stops recording and returns the slot's verify commit handle.
    pub(crate) fn take_linear_verify_commit(
        &mut self,
    ) -> Result<SlotVerifyCommit, MlxRuntimeError> {
        self.verify_recorder.take().ok_or_else(|| {
            forward_error("a linear verify commit was taken without starting verify")
        })
    }

    /// Discards any in-flight verify recorder after an error so subsequent
    /// forwards do not retain transient verify buffers.
    pub(crate) fn cancel_linear_verify(&mut self) {
        self.verify_recorder = None;
    }

    /// Rolls the slot back from `commit.verified_token_count` rows to the
    /// accepted prefix `kept_token_count` (`1..=verified_token_count`).
    /// Returns `true` when any tensor was rewritten and needs evaluation.
    pub(crate) fn commit_linear_verify(
        &mut self,
        runtime: &MlxRuntime,
        commit: SlotVerifyCommit,
        kept_token_count: i32,
    ) -> Result<bool, MlxRuntimeError> {
        if kept_token_count <= 0 || kept_token_count > commit.verified_token_count {
            return Err(forward_error(
                "kept linear verify token count is out of bounds",
            ));
        }
        let target_position = commit.pre_position + kept_token_count;
        if let Some(ring_append) = commit.sliding_ring_append {
            self.commit_sliding_ring_append(
                runtime,
                ring_append,
                target_position,
                kept_token_count,
            )?;
            if kept_token_count < commit.verified_token_count {
                self.rewind_convolution_windows(
                    runtime,
                    commit.convolution_windows,
                    kept_token_count,
                )?;
            }
            return Ok(true);
        }
        if kept_token_count == commit.verified_token_count {
            return Ok(false);
        }
        let discarded = commit.verified_token_count - kept_token_count;
        self.rewind_keys_and_values(
            runtime,
            commit.sliding_chronological_kv,
            target_position,
            discarded,
        )?;
        self.rewind_convolution_windows(runtime, commit.convolution_windows, kept_token_count)?;
        Ok(true)
    }

    fn commit_sliding_ring_append(
        &mut self,
        runtime: &MlxRuntime,
        ring_append: SlidingRingAppend,
        target_position: i32,
        kept_token_count: i32,
    ) -> Result<(), MlxRuntimeError> {
        let SlotKeysAndValues::SlidingWindow(rotating) = &mut self.keys_and_values else {
            return Err(forward_error(
                "sliding ring append commit requires a sliding-window slot",
            ));
        };
        let (Some(stored_keys), Some(stored_values)) = (rotating.keys(), rotating.values()) else {
            return Err(forward_error(
                "sliding slot missing ring slabs for deferred verify commit",
            ));
        };
        let (updated_keys, updated_values, next_write_index) = write_ring_prefix(
            runtime,
            stored_keys,
            stored_values,
            &ring_append.new_keys,
            &ring_append.new_values,
            ring_append.pre_ring_write_index,
            rotating.window_size(),
            kept_token_count,
        )?;
        rotating.restore_from_blocks(
            updated_keys,
            updated_values,
            target_position,
            next_write_index,
        )
    }

    fn rewind_keys_and_values(
        &mut self,
        runtime: &MlxRuntime,
        sliding_chronological_kv: Option<(MlxArray, MlxArray)>,
        target_position: i32,
        discarded: i32,
    ) -> Result<(), MlxRuntimeError> {
        match &mut self.keys_and_values {
            SlotKeysAndValues::WholeContext(growing) => {
                growing.truncate_to_offset(target_position)?;
            }
            SlotKeysAndValues::SlidingWindow(rotating) => {
                let (chronological_keys, chronological_values) = sliding_chronological_kv
                    .ok_or_else(|| {
                        forward_error("sliding slot missing chronological KV for linear rewind")
                    })?;
                let stop = chronological_keys.shape()[2] - discarded;
                let keep_len = target_position.min(rotating.window_size());
                let start = stop - keep_len;
                let rewound_keys =
                    slice_contiguous_sequence_range(runtime, &chronological_keys, start, stop)?;
                let rewound_values =
                    slice_contiguous_sequence_range(runtime, &chronological_values, start, stop)?;
                rotating.restore_from_blocks(
                    rewound_keys,
                    rewound_values,
                    target_position,
                    keep_len,
                )?;
            }
        }
        Ok(())
    }

    fn rewind_convolution_windows(
        &mut self,
        runtime: &MlxRuntime,
        recorded_windows: [Option<MlxArray>; 4],
        kept_token_count: i32,
    ) -> Result<(), MlxRuntimeError> {
        let rolling_tokens = self.shape.convolution_kernel_tokens.saturating_sub(1);
        for (window_index, (window_state, recorded_input)) in self
            .convolution_windows
            .iter_mut()
            .zip(recorded_windows)
            .enumerate()
        {
            let causal_window = recorded_input.ok_or_else(|| {
                forward_error("slot missing convolution window buffer for linear rewind")
            })?;
            let width = self.shape.convolution_widths()[window_index];
            let rewound_view = runtime.slice(
                &causal_window,
                &[0, kept_token_count, 0],
                &[1, kept_token_count + rolling_tokens, width],
                &[1, 1, 1],
            )?;
            let rewound_state = runtime.build_contiguous_row_major_copy(&rewound_view)?;
            window_state.replace_state(rewound_state)?;
        }
        Ok(())
    }

    /// Updates one convolution rolling window and, when a multi-token linear
    /// verify pass is active, retains its `[1, (kernel - 1) + tokens, width]`
    /// causal input so commit can rewind to any kept prefix in O(1).
    pub(crate) fn update_convolution(
        &mut self,
        window: ConvolutionWindow,
        runtime: &MlxRuntime,
        rows: &MlxArray,
        token_count: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let causal_window =
            self.convolution_windows[window as usize].update(runtime, rows, token_count)?;
        if token_count > 1
            && let Some(recorder) = self.verify_recorder.as_mut()
        {
            recorder.convolution_windows[window as usize] = Some(causal_window.retain()?);
        }
        Ok(causal_window)
    }

    /// The absolute position of the next token this slot's run reads.
    pub(crate) fn next_position(&self) -> i32 {
        match &self.keys_and_values {
            SlotKeysAndValues::WholeContext(growing) => growing.offset_tokens(),
            SlotKeysAndValues::SlidingWindow(rotating) => rotating.absolute_position(),
        }
    }

    /// Stores the chunk's keys and values and returns everything attention
    /// may read, with positions.
    pub(crate) fn append_keys_and_values(
        &mut self,
        runtime: &MlxRuntime,
        new_keys: &MlxArray,
        new_values: &MlxArray,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<AttentionView, MlxRuntimeError> {
        let first_new_position = self.next_position();
        let new_token_count = new_keys.shape()[2];
        let end_position = first_new_position + new_token_count;
        if let Some(ring_view) = self.try_append_full_sliding_ring_batch(
            runtime,
            new_keys,
            new_values,
            first_new_position,
            new_token_count,
            end_position,
        )? {
            return Ok(ring_view);
        }
        let updated = self.update_keys_and_values(
            runtime,
            new_keys,
            new_values,
            first_new_position,
            new_token_count,
            performance_attribution,
        )?;
        let key_count = updated.keys.shape()[2];
        self.record_verify_kv(new_token_count, &updated.keys, &updated.values)?;
        Ok(AttentionView {
            query_positions: consecutive_positions(runtime, first_new_position, end_position)?,
            key_positions: key_positions(
                runtime,
                end_position,
                key_count,
                updated.rotated_write_slot,
            )?,
            keys: updated.keys,
            values: updated.values,
            keys_slab: updated.keys_slab,
            values_slab: updated.values_slab,
        })
    }

    /// Zero-reorder, row-contiguous multi-token update for a full sliding-window
    /// ring buffer (`T = 2..=window_size`).
    ///
    /// Concatenates `[stored_ring, new_tokens]` directly (`[1, H, W + T, D]`,
    /// row-contiguous) and pairs it with `[ring_positions, new_positions]` so
    /// fused SDPA runs with zero `temporal_order` copies and zero hidden
    /// `g2_copy` dispatches. During speculative verify, the ring slab is left
    /// untouched until `commit_linear_verify(kept)` writes only `0..kept` rows.
    fn try_append_full_sliding_ring_batch(
        &mut self,
        runtime: &MlxRuntime,
        new_keys: &MlxArray,
        new_values: &MlxArray,
        first_new_position: i32,
        new_token_count: i32,
        end_position: i32,
    ) -> Result<Option<AttentionView>, MlxRuntimeError> {
        let SlotKeysAndValues::SlidingWindow(rotating) = &mut self.keys_and_values else {
            return Ok(None);
        };
        let window_size = rotating.window_size();
        if new_token_count <= 1
            || new_token_count > window_size
            || rotating.absolute_position() < window_size
        {
            return Ok(None);
        }
        let (Some(stored_keys), Some(stored_values)) = (rotating.keys(), rotating.values()) else {
            return Ok(None);
        };
        let pre_ring_write_index = rotating.ring_write_index();
        let attention_keys = runtime.concatenate_axis(&[stored_keys, new_keys], 2)?;
        let attention_values = runtime.concatenate_axis(&[stored_values, new_values], 2)?;
        let ring_positions = key_positions(
            runtime,
            first_new_position,
            window_size,
            Some(pre_ring_write_index),
        )?;
        let query_positions = consecutive_positions(runtime, first_new_position, end_position)?;
        let all_key_positions =
            runtime.concatenate_axis(&[&ring_positions, &query_positions], 0)?;

        if let Some(recorder) = self.verify_recorder.as_mut() {
            recorder.verified_token_count = new_token_count;
            recorder.sliding_ring_append = Some(SlidingRingAppend {
                new_keys: new_keys.retain()?,
                new_values: new_values.retain()?,
                pre_ring_write_index,
            });
        } else {
            let (updated_keys, updated_values, next_write_index) = write_ring_prefix(
                runtime,
                stored_keys,
                stored_values,
                new_keys,
                new_values,
                pre_ring_write_index,
                window_size,
                new_token_count,
            )?;
            rotating.restore_from_blocks(
                updated_keys,
                updated_values,
                end_position,
                next_write_index,
            )?;
        }

        Ok(Some(AttentionView {
            keys: attention_keys,
            values: attention_values,
            keys_slab: None,
            values_slab: None,
            query_positions,
            key_positions: all_key_positions,
        }))
    }

    fn update_keys_and_values(
        &mut self,
        runtime: &MlxRuntime,
        new_keys: &MlxArray,
        new_values: &MlxArray,
        first_new_position: i32,
        new_token_count: i32,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<UpdatedSlotKv, MlxRuntimeError> {
        match &mut self.keys_and_values {
            SlotKeysAndValues::WholeContext(growing) => {
                let (keys, values) =
                    growing.update_and_fetch(runtime, new_keys, new_values, first_new_position)?;
                let keys_slab = growing.keys_state().map(MlxArray::retain).transpose()?;
                let values_slab = growing.values_state().map(MlxArray::retain).transpose()?;
                Ok(UpdatedSlotKv {
                    keys,
                    values,
                    keys_slab,
                    values_slab,
                    rotated_write_slot: None,
                })
            }
            SlotKeysAndValues::SlidingWindow(rotating) => {
                let (keys, values) = rotating.update_and_fetch(
                    runtime,
                    new_keys,
                    new_values,
                    performance_attribution,
                )?;
                // A single reply token is written in place, so the slab is in
                // ring order. A prompt chunk comes back oldest first.
                let rotated_write_slot =
                    (new_token_count == 1).then(|| rotating.ring_write_index());
                Ok(UpdatedSlotKv {
                    keys,
                    values,
                    keys_slab: None,
                    values_slab: None,
                    rotated_write_slot,
                })
            }
        }
    }

    fn record_verify_kv(
        &mut self,
        new_token_count: i32,
        keys: &MlxArray,
        values: &MlxArray,
    ) -> Result<(), MlxRuntimeError> {
        let Some(recorder) = self.verify_recorder.as_mut() else {
            return Ok(());
        };
        recorder.verified_token_count = new_token_count;
        if new_token_count > 1 && self.attention_span == AttentionSpan::SlidingWindow {
            recorder.sliding_chronological_kv = Some((keys.retain()?, values.retain()?));
        }
        Ok(())
    }

    /// Every array this slot holds.
    pub(crate) fn append_arrays<'state>(&'state self, arrays: &mut Vec<&'state MlxArray>) {
        match &self.keys_and_values {
            SlotKeysAndValues::WholeContext(growing) => {
                arrays.extend(growing.keys_state());
                arrays.extend(growing.values_state());
            }
            SlotKeysAndValues::SlidingWindow(rotating) => {
                arrays.extend(rotating.keys());
                arrays.extend(rotating.values());
            }
        }
        for convolution_window in &self.convolution_windows {
            arrays.extend(convolution_window.state());
        }
    }

    pub(super) fn payload_byte_count(&self) -> u64 {
        let mut arrays = Vec::new();
        self.append_arrays(&mut arrays);
        let mut payload_byte_count = 0_u64;
        for array in arrays {
            payload_byte_count = payload_byte_count.saturating_add(array.byte_count() as u64);
        }
        payload_byte_count
    }

    /// A copy that a later restore returns to. The arrays are shared
    /// handles, so the copy costs no array memory.
    pub(super) fn snapshot(&self) -> Result<Self, MlxRuntimeError> {
        let mut copy = Self::empty(self.attention_span, self.shape)?;
        match (&self.keys_and_values, &mut copy.keys_and_values) {
            (
                SlotKeysAndValues::WholeContext(growing),
                SlotKeysAndValues::WholeContext(growing_copy),
            ) => growing_copy.restore_allocation_checkpoint(growing.allocation_checkpoint()?)?,
            (
                SlotKeysAndValues::SlidingWindow(rotating),
                SlotKeysAndValues::SlidingWindow(rotating_copy),
            ) => rotating_copy.restore_allocation_checkpoint(rotating.allocation_checkpoint()?)?,
            _ => return Err(forward_error("a slot's copy took another attention span")),
        }
        for (window, window_copy) in self
            .convolution_windows
            .iter()
            .zip(copy.convolution_windows.iter_mut())
        {
            window_copy.restore_checkpoint(window.checkpoint()?);
        }
        Ok(copy)
    }
}
