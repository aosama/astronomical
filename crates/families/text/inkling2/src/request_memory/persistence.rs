//! A request's memory as the named tensors the `astro_ssd_prompt_cache`
//! keeps (issue #2775, principle 5).
//!
//! Each memory slot of the forward plan persists as one entry of an
//! `AstroDecoderStateCacheLayout`, in the kinds engine-core already
//! defines: a whole-context slot's keys and values grow with the prompt and
//! are saved a block of tokens at a time; a sliding slot's window and its
//! two counters, and every slot's four convolution windows, are saved whole
//! at a boundary. The memory itself stays the family's own value: this
//! module only says how it is written out and read back.

use std::collections::HashMap;
use std::ops::Range;

use engine_core::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayout,
    AstroDecoderStateCacheLayoutError, AstroDecoderStateCacheTensorDtype,
    AstroDecoderStateCacheTensorLayout,
};
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::Inkling2RequestMemory;
use crate::network::forward_error;
use crate::pack::{AttentionShape, AttentionSpan, PackDescription};
use crate::plan::ForwardPlan;

/// The role names of a slot's persisted tensors. The rotating counters'
/// names are engine-core's own.
pub(super) const ATTENTION_KEYS_ROLE: &str = "attention.keys";
pub(super) const ATTENTION_VALUES_ROLE: &str = "attention.values";
pub(super) const ABSOLUTE_POSITION_ROLE: &str = "attention.absolute_position";
pub(super) const RING_WRITE_INDEX_ROLE: &str = "attention.ring_write_index";
pub(super) const CONVOLUTION_WINDOW_ROLES: [&str; 4] = [
    "convolution.key",
    "convolution.value",
    "convolution.post_attention",
    "convolution.post_expert",
];

/// The name a slot's tensor is saved under, as engine-core names a
/// persisted tensor: `layer_<entry>_<role>`, the entry being the slot.
pub(super) fn persisted_tensor_name(memory_slot: usize, role: &str) -> String {
    format!("layer_{memory_slot}_{role}")
}

/// What a pack's request memory persists as: one composite entry per slot
/// of its forward plan.
pub(crate) fn persistence_layout(
    plan: &ForwardPlan,
    description: &PackDescription,
    whole_context_growth_tokens: usize,
) -> Result<AstroDecoderStateCacheLayout, AstroDecoderStateCacheLayoutError> {
    let dtype = activation_dtype(description);
    let attention = &description.attention;
    let mut slot_layouts = Vec::with_capacity(plan.memory_slots().len());
    for attention_span in plan.memory_slots() {
        let attention_layout = match attention_span {
            AttentionSpan::WholeContext => {
                AstroDecoderStateCacheLayerLayout::append_only_attention(
                    AstroDecoderStateCacheTensorLayout::sequence(
                        ATTENTION_KEYS_ROLE,
                        dtype,
                        key_value_dimensions(attention, 0),
                        2,
                    ),
                    AstroDecoderStateCacheTensorLayout::sequence(
                        ATTENTION_VALUES_ROLE,
                        dtype,
                        key_value_dimensions(attention, 0),
                        2,
                    ),
                    whole_context_growth_tokens,
                )
            }
            AttentionSpan::SlidingWindow => {
                let window_tokens = attention.sliding_window_tokens as usize;
                AstroDecoderStateCacheLayerLayout::rotating_window_attention(
                    AstroDecoderStateCacheTensorLayout::fixed(
                        ATTENTION_KEYS_ROLE,
                        dtype,
                        key_value_dimensions(attention, window_tokens),
                    ),
                    AstroDecoderStateCacheTensorLayout::fixed(
                        ATTENTION_VALUES_ROLE,
                        dtype,
                        key_value_dimensions(attention, window_tokens),
                    ),
                    window_tokens,
                )
            }
        };
        let mut components = vec![attention_layout];
        components.extend(convolution_window_layouts(description, dtype));
        slot_layouts.push(AstroDecoderStateCacheLayerLayout::composite(components));
    }
    AstroDecoderStateCacheLayout::new(slot_layouts)
}

/// `[1, key-value heads, tokens, head dimension]`, the shape stored keys
/// and values have; a growing slab's token count is left open.
fn key_value_dimensions(attention: &AttentionShape, token_count: usize) -> Vec<usize> {
    vec![
        1,
        attention.key_value_head_count as usize,
        token_count,
        attention.head_dimension as usize,
    ]
}

/// A slot's four convolution windows, each the last `kernel − 1` rows of
/// the width it reads.
fn convolution_window_layouts(
    description: &PackDescription,
    dtype: AstroDecoderStateCacheTensorDtype,
) -> Vec<AstroDecoderStateCacheLayerLayout> {
    let rolling_rows = (description.convolution_kernel_tokens as usize).saturating_sub(1);
    let key_value_width = description.attention.key_value_width() as usize;
    let hidden_size = description.hidden_size as usize;
    let widths = [key_value_width, key_value_width, hidden_size, hidden_size];
    let mut layouts = Vec::with_capacity(widths.len());
    for (role, width) in CONVOLUTION_WINDOW_ROLES.iter().zip(widths) {
        layouts.push(AstroDecoderStateCacheLayerLayout::recurrent_tensor(
            AstroDecoderStateCacheTensorLayout::fixed(*role, dtype, vec![1, rolling_rows, width]),
        ));
    }
    layouts
}

fn activation_dtype(description: &PackDescription) -> AstroDecoderStateCacheTensorDtype {
    match description.activation_element_bytes {
        4 => AstroDecoderStateCacheTensorDtype::Float32,
        _ => AstroDecoderStateCacheTensorDtype::BFloat16,
    }
}

impl Inkling2RequestMemory {
    /// The whole-context slots' keys and values of the tokens in
    /// `token_range`: one block of a prompt as the sequence tensors save it.
    pub(crate) fn sequence_tensors(
        &self,
        runtime: &MlxRuntime,
        token_range: Range<i32>,
    ) -> Result<HashMap<String, MlxArray>, MlxRuntimeError> {
        let mut tensors = HashMap::new();
        for (memory_slot, slot) in self.slots.iter().enumerate() {
            slot.append_sequence_tensors(runtime, memory_slot, token_range.clone(), &mut tensors)?;
        }
        Ok(tensors)
    }

    /// Every slot's state that is saved whole at a prompt boundary.
    pub(crate) fn boundary_tensors(
        &self,
        runtime: &MlxRuntime,
    ) -> Result<HashMap<String, MlxArray>, MlxRuntimeError> {
        let mut tensors = HashMap::new();
        for (memory_slot, slot) in self.slots.iter().enumerate() {
            slot.append_boundary_tensors(runtime, memory_slot, &mut tensors)?;
        }
        Ok(tensors)
    }

    /// Puts back what grows with the prompt from its blocks, in order: the
    /// first of a restore's two steps.
    pub(crate) fn restore_sequence(
        &mut self,
        runtime: &MlxRuntime,
        sequence_blocks: &[HashMap<String, MlxArray>],
        restored_token_count: i32,
    ) -> Result<(), MlxRuntimeError> {
        if restored_token_count <= 0 {
            return Err(forward_error("a restore puts back at least one token"));
        }
        for (memory_slot, slot) in self.slots.iter_mut().enumerate() {
            slot.restore_sequence(runtime, memory_slot, sequence_blocks, restored_token_count)?;
        }
        self.restored_token_count = Some(restored_token_count);
        Ok(())
    }

    /// Puts back what the boundary saved whole: the second step. The
    /// boundary must be the one at the token the sequence was restored to.
    pub(crate) fn absorb_boundary(
        &mut self,
        runtime: &MlxRuntime,
        boundary: &HashMap<String, MlxArray>,
    ) -> Result<(), MlxRuntimeError> {
        let restored_token_count = self
            .restored_token_count
            .ok_or_else(|| forward_error("a boundary is put back before its blocks"))?;
        for (memory_slot, slot) in self.slots.iter_mut().enumerate() {
            slot.absorb_boundary(runtime, memory_slot, boundary, restored_token_count)?;
        }
        Ok(())
    }

    /// Both steps of a restore, for a caller that holds the blocks and the
    /// boundary together.
    pub(crate) fn restore(
        &mut self,
        runtime: &MlxRuntime,
        sequence_blocks: &[HashMap<String, MlxArray>],
        restored_token_count: i32,
        boundary: &HashMap<String, MlxArray>,
    ) -> Result<(), MlxRuntimeError> {
        self.restore_sequence(runtime, sequence_blocks, restored_token_count)?;
        self.absorb_boundary(runtime, boundary)
    }
}

#[cfg(test)]
#[path = "persistence_tests.rs"]
mod persistence_tests;
