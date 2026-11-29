//! What one visit carries from token to token: its attention keys and
//! values and the rows its four short convolutions look back on.
//!
//! The owners live in the request's `astro_decoder_state_cache`. This
//! module is the only place the forward touches them, so the forward's
//! arithmetic never depends on how a window is stored.

use engine_core::{AstroDecoderStateCacheState, ConvolutionState, ConvolvedAttentionOwner};
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::array_helpers::{float32_scalar, forward_error};

/// Which of a visit's four convolution windows a convolution reads.
#[derive(Clone, Copy)]
pub(crate) enum ConvolutionWindow {
    Key = 0,
    Value = 1,
    PostAttention = 2,
    PostExpert = 3,
}

const CONVOLUTION_WINDOW_COUNT: usize = 4;

/// The keys and values attention reads after a visit appended its own, with
/// the absolute position of every query and every key.
pub(crate) struct AttentionView {
    pub(crate) keys: MlxArray,
    pub(crate) values: MlxArray,
    /// `[query_count]`, float32.
    pub(crate) query_positions: MlxArray,
    /// `[key_count]`, float32.
    pub(crate) key_positions: MlxArray,
}

pub(crate) struct VisitState<'state> {
    attention: &'state mut ConvolvedAttentionOwner,
    convolution_windows: &'state mut [ConvolutionState],
}

impl<'state> VisitState<'state> {
    pub(crate) fn of_layer(
        layer_state: &'state mut AstroDecoderStateCacheState,
    ) -> Result<Self, MlxRuntimeError> {
        match layer_state {
            AstroDecoderStateCacheState::ConvolvedAttention {
                attention,
                convolution_windows,
            } if convolution_windows.len() == CONVOLUTION_WINDOW_COUNT => Ok(Self {
                attention,
                convolution_windows,
            }),
            _ => Err(forward_error(
                "a visit's decoder state must hold attention and four convolution windows",
            )),
        }
    }

    pub(crate) fn convolution_window(
        &mut self,
        window: ConvolutionWindow,
    ) -> &mut ConvolutionState {
        &mut self.convolution_windows[window as usize]
    }

    /// The absolute position of the next token this visit reads.
    pub(crate) fn next_position(&self) -> i32 {
        match &*self.attention {
            ConvolvedAttentionOwner::AppendOnly(growing) => growing.offset_tokens(),
            ConvolvedAttentionOwner::Rotating(rotating) => rotating.absolute_position(),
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
        let (keys, values, rotated_write_slot) = match &mut *self.attention {
            ConvolvedAttentionOwner::AppendOnly(growing) => {
                let (keys, values) =
                    growing.update_and_fetch(runtime, new_keys, new_values, first_new_position)?;
                (keys, values, None)
            }
            ConvolvedAttentionOwner::Rotating(rotating) => {
                let (keys, values) = rotating.update_and_fetch(
                    runtime,
                    new_keys,
                    new_values,
                    performance_attribution,
                )?;
                // A single reply token is written in place, so the slab is in
                // convolution window order. A prompt chunk comes back oldest first.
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

    /// The arrays this visit wrote. A caller that evaluates between visits
    /// includes them, or the windows would stay lazy and pin the chunk.
    pub(crate) fn written_arrays(&self) -> Vec<&MlxArray> {
        let mut written_arrays = Vec::with_capacity(2 + CONVOLUTION_WINDOW_COUNT);
        append_written_arrays(
            self.attention,
            self.convolution_windows,
            &mut written_arrays,
        );
        written_arrays
    }
}

/// The arrays one layer of visit state holds; none for any other layer.
pub(crate) fn written_arrays_of_layer(layer_state: &AstroDecoderStateCacheState) -> Vec<&MlxArray> {
    let mut written_arrays = Vec::new();
    if let AstroDecoderStateCacheState::ConvolvedAttention {
        attention,
        convolution_windows,
    } = layer_state
    {
        append_written_arrays(attention, convolution_windows, &mut written_arrays);
    }
    written_arrays
}

fn append_written_arrays<'state>(
    attention: &'state ConvolvedAttentionOwner,
    convolution_windows: &'state [ConvolutionState],
    written_arrays: &mut Vec<&'state MlxArray>,
) {
    match attention {
        ConvolvedAttentionOwner::AppendOnly(growing) => {
            written_arrays.extend(growing.keys_state());
            written_arrays.extend(growing.values_state());
        }
        ConvolvedAttentionOwner::Rotating(rotating) => {
            written_arrays.extend(rotating.keys());
            written_arrays.extend(rotating.values());
        }
    }
    for convolution_window in convolution_windows {
        written_arrays.extend(convolution_window.state());
    }
}

fn consecutive_positions(
    runtime: &MlxRuntime,
    first_position: i32,
    end_position: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.arange_f32(f64::from(first_position), f64::from(end_position), 1.0)?)
}

/// The absolute position each stored key holds.
///
/// The keys are the `key_count` positions ending at `end_position`. Oldest
/// first they are consecutive. In convolution window order the newest key sits just
/// before `rotated_write_slot`, so slot `s` holds the key that is
/// `(s - rotated_write_slot) mod key_count` places after the oldest.
pub(crate) fn key_positions(
    runtime: &MlxRuntime,
    end_position: i32,
    key_count: i32,
    rotated_write_slot: Option<i32>,
) -> Result<MlxArray, MlxRuntimeError> {
    let oldest_position = end_position - key_count;
    let Some(write_slot) = rotated_write_slot else {
        return consecutive_positions(runtime, oldest_position, end_position);
    };
    let slots = runtime.arange_f32(0.0, f64::from(key_count), 1.0)?;
    // Adding the key count first keeps the left side of the remainder
    // non-negative, so the result does not depend on how MLX rounds a
    // negative remainder.
    let shift = float32_scalar(runtime, (key_count - write_slot) as f32)?;
    let ring_length = float32_scalar(runtime, key_count as f32)?;
    let places_after_oldest = runtime.remainder(&runtime.add(&slots, &shift)?, &ring_length)?;
    let oldest = float32_scalar(runtime, oldest_position as f32)?;
    Ok(runtime.add(&places_after_oldest, &oldest)?)
}
