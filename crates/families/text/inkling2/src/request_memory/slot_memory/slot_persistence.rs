//! One memory slot written out as named tensors and read back.

use std::collections::HashMap;
use std::ops::Range;

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::{SlotKeysAndValues, SlotMemory};
use crate::network::forward_error;
use crate::request_memory::persistence::{
    ABSOLUTE_POSITION_ROLE, ATTENTION_KEYS_ROLE, ATTENTION_VALUES_ROLE, CONVOLUTION_WINDOW_ROLES,
    RING_WRITE_INDEX_ROLE, persisted_tensor_name,
};

/// The token axis of stored keys and values, `[1, heads, tokens, dim]`.
const TOKEN_AXIS: usize = 2;

impl SlotMemory {
    /// A whole-context slot's keys and values of `token_range`. A sliding
    /// slot has none: its window is saved at the boundary.
    pub(in crate::request_memory) fn append_sequence_tensors(
        &self,
        runtime: &MlxRuntime,
        memory_slot: usize,
        token_range: Range<i32>,
        tensors: &mut HashMap<String, MlxArray>,
    ) -> Result<(), MlxRuntimeError> {
        let SlotKeysAndValues::WholeContext(growing) = &self.keys_and_values else {
            return Ok(());
        };
        if token_range.start < 0
            || token_range.end > growing.offset_tokens()
            || token_range.is_empty()
        {
            return Err(forward_error(
                "a saved block reaches past what the slot has read",
            ));
        }
        let (Some(keys), Some(values)) = (growing.keys_state(), growing.values_state()) else {
            return Err(forward_error("a slot that has read tokens holds no keys"));
        };
        for (role, slab) in [(ATTENTION_KEYS_ROLE, keys), (ATTENTION_VALUES_ROLE, values)] {
            tensors.insert(
                persisted_tensor_name(memory_slot, role),
                token_slice(runtime, slab, &token_range)?,
            );
        }
        Ok(())
    }

    /// A sliding slot's window with its two counters, and every slot's
    /// convolution windows.
    pub(in crate::request_memory) fn append_boundary_tensors(
        &self,
        runtime: &MlxRuntime,
        memory_slot: usize,
        tensors: &mut HashMap<String, MlxArray>,
    ) -> Result<(), MlxRuntimeError> {
        if let SlotKeysAndValues::SlidingWindow(rotating) = &self.keys_and_values {
            let (Some(keys), Some(values)) = (rotating.keys(), rotating.values()) else {
                return Err(forward_error(
                    "a boundary is taken before the slot read a token",
                ));
            };
            tensors.insert(
                persisted_tensor_name(memory_slot, ATTENTION_KEYS_ROLE),
                keys.retain()?,
            );
            tensors.insert(
                persisted_tensor_name(memory_slot, ATTENTION_VALUES_ROLE),
                values.retain()?,
            );
            for (role, counter_value) in [
                (ABSOLUTE_POSITION_ROLE, rotating.absolute_position()),
                (RING_WRITE_INDEX_ROLE, rotating.ring_write_index()),
            ] {
                tensors.insert(
                    persisted_tensor_name(memory_slot, role),
                    runtime.array_from_f32(&[counter_value as f32], &[1])?,
                );
            }
        }
        for (role, window) in CONVOLUTION_WINDOW_ROLES
            .iter()
            .zip(&self.convolution_windows)
        {
            let state = window
                .state()
                .ok_or_else(|| forward_error("a boundary is taken before the slot read a token"))?;
            tensors.insert(persisted_tensor_name(memory_slot, role), state.retain()?);
        }
        Ok(())
    }

    /// Puts the slot back as it was after `restored_token_count` tokens.
    pub(in crate::request_memory) fn restore(
        &mut self,
        runtime: &MlxRuntime,
        memory_slot: usize,
        sequence_blocks: &[HashMap<String, MlxArray>],
        restored_token_count: i32,
        boundary: &HashMap<String, MlxArray>,
    ) -> Result<(), MlxRuntimeError> {
        self.restore_keys_and_values(
            runtime,
            memory_slot,
            sequence_blocks,
            restored_token_count,
            boundary,
        )?;
        for (role, window) in CONVOLUTION_WINDOW_ROLES
            .iter()
            .zip(&mut self.convolution_windows)
        {
            window.restore_from_snapshot(saved(boundary, memory_slot, role)?.retain()?);
        }
        Ok(())
    }

    /// The slot's keys and values: a whole-context slot's from its blocks,
    /// a sliding slot's window from the boundary.
    fn restore_keys_and_values(
        &mut self,
        runtime: &MlxRuntime,
        memory_slot: usize,
        sequence_blocks: &[HashMap<String, MlxArray>],
        restored_token_count: i32,
        boundary: &HashMap<String, MlxArray>,
    ) -> Result<(), MlxRuntimeError> {
        let growth_tokens = self.shape.whole_context_growth_tokens;
        match &mut self.keys_and_values {
            SlotKeysAndValues::WholeContext(growing) => {
                let keys = block_slices(sequence_blocks, memory_slot, ATTENTION_KEYS_ROLE)?;
                let values = block_slices(sequence_blocks, memory_slot, ATTENTION_VALUES_ROLE)?;
                growing.restore_from_block_slices(
                    runtime,
                    &keys,
                    &values,
                    restored_token_count,
                    growth_tokens,
                )
            }
            SlotKeysAndValues::SlidingWindow(rotating) => {
                let absolute_position = counter(boundary, memory_slot, ABSOLUTE_POSITION_ROLE)?;
                if absolute_position != restored_token_count {
                    return Err(forward_error("a sliding window was saved at another token"));
                }
                rotating.restore_from_blocks(
                    saved(boundary, memory_slot, ATTENTION_KEYS_ROLE)?.retain()?,
                    saved(boundary, memory_slot, ATTENTION_VALUES_ROLE)?.retain()?,
                    absolute_position,
                    counter(boundary, memory_slot, RING_WRITE_INDEX_ROLE)?,
                )
            }
        }
    }
}

/// Rows `token_range` of a `[1, heads, tokens, dim]` slab.
fn token_slice(
    runtime: &MlxRuntime,
    slab: &MlxArray,
    token_range: &Range<i32>,
) -> Result<MlxArray, MlxRuntimeError> {
    let mut starts = vec![0; 4];
    let mut stops = slab.shape();
    starts[TOKEN_AXIS] = token_range.start;
    stops[TOKEN_AXIS] = token_range.end;
    Ok(runtime.slice(slab, &starts, &stops, &[1, 1, 1, 1])?)
}

fn saved<'boundary>(
    tensors: &'boundary HashMap<String, MlxArray>,
    memory_slot: usize,
    role: &str,
) -> Result<&'boundary MlxArray, MlxRuntimeError> {
    let name = persisted_tensor_name(memory_slot, role);
    tensors
        .get(&name)
        .ok_or_else(|| forward_error(&format!("the saved memory has no {name}")))
}

/// One saved counter, which is a whole number stored as float32.
fn counter(
    tensors: &HashMap<String, MlxArray>,
    memory_slot: usize,
    role: &str,
) -> Result<i32, MlxRuntimeError> {
    let values = saved(tensors, memory_slot, role)?.to_vec_f32()?;
    match values.as_slice() {
        [value] if value.fract() == 0.0 && *value >= 0.0 => Ok(*value as i32),
        _ => Err(forward_error("a saved counter is not one whole number")),
    }
}

/// The slot's `role` tensor of every block, in order.
fn block_slices<'blocks>(
    sequence_blocks: &'blocks [HashMap<String, MlxArray>],
    memory_slot: usize,
    role: &str,
) -> Result<Vec<&'blocks MlxArray>, MlxRuntimeError> {
    let mut slices = Vec::with_capacity(sequence_blocks.len());
    for block in sequence_blocks {
        slices.push(saved(block, memory_slot, role)?);
    }
    Ok(slices)
}
