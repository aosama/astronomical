//! One memory slot: the keys and values one run of a layer attends over,
//! and the rows its four short convolutions look back on.

use engine_core::{ConvolutionState, FullAttentionKeyValueState, RotatingKeyValueState};
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::key_positions::{consecutive_positions, key_positions};

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the shell calls it once FamilyDecoderState persists"
    )
)]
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
    /// `[query_count]`, float32.
    pub(crate) query_positions: MlxArray,
    /// `[key_count]`, float32.
    pub(crate) key_positions: MlxArray,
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

/// One memory slot: what one run of one layer keeps between tokens.
pub(crate) struct SlotMemory {
    keys_and_values: SlotKeysAndValues,
    convolution_windows: [ConvolutionState; 4],
    attention_span: AttentionSpan,
    shape: SlotShape,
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
        })
    }

    pub(crate) fn convolution_window(
        &mut self,
        window: ConvolutionWindow,
    ) -> &mut ConvolutionState {
        &mut self.convolution_windows[window as usize]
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
        let (keys, values, rotated_write_slot) = match &mut self.keys_and_values {
            SlotKeysAndValues::WholeContext(growing) => {
                let (keys, values) =
                    growing.update_and_fetch(runtime, new_keys, new_values, first_new_position)?;
                (keys, values, None)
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
                let rotated_write_slot = if new_token_count == 1 {
                    Some(rotating.ring_write_index())
                } else {
                    None
                };
                (keys, values, rotated_write_slot)
            }
        };
        let end_position = first_new_position + new_token_count;
        let key_count = keys.shape()[2];
        Ok(AttentionView {
            query_positions: consecutive_positions(runtime, first_new_position, end_position)?,
            key_positions: key_positions(runtime, end_position, key_count, rotated_write_slot)?,
            keys,
            values,
        })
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
