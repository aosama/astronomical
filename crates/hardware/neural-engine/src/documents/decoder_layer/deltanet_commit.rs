//! Algebraic WY commit of an accepted speculative prefix (`1..=W`) into
//! DeltaNet `MLState` tensors (`conv_state_<L>` and `rec_state_<L>`).
//!
//! During `verify_<W>`, DeltaNet layers run their full single-chunk WY pass on
//! ANE without mutating `conv_state_<L>` or `rec_state_<L>`, emitting the
//! compact per-layer intermediates (`verify_k`, `verify_v_prime`,
//! `verify_gamma`, `verify_conv_seq`). Because `T = (I + A)^(-1)` is unit lower
//! triangular, rows `0..a` of `V'` depend strictly on tokens `0..a` with zero
//! contamination from rejected tokens `a..W`. Once target sampling picks
//! accepted length `a` (`1 <= a <= W`), this module applies the exact algebraic
//! state transition in `f32` directly onto `CoreMlState`:
//!
//! ```text
//! S_a    = exp(gamma_{a-1}) * S_0
//!        + sum_{i=0..a-1} exp(gamma_{a-1} - gamma_i) * v'_i * k_i^T
//! conv_a = conv_seq[:, a .. a + conv_window]
//! ```
//!
//! Running the commit over `CoreMlState` avoids both re-running decoder layers
//! and emitting an extra zero-weight Core ML MIL function (which Core ML's
//! MIL->EIR CPU fallback rejects when multiple `write_state`s share a function).

use super::feature_names::layer_feature_name;
use super::layer_error::DecoderLayerError;
use super::layer_shape::DeltaNetMixerShape;
use super::stateful_decoder_interface::{
    CONVOLUTION_STATE_PREFIX, DecoderLayerKind, RECURRENT_STATE_PREFIX,
};
use crate::core_ml::{CoreMlGraphProgram, CoreMlProgramError, CoreMlState};
use crate::documents::gated_delta_layout::{GatedDeltaHeads, LOWEST_LOG_DECAY};
use crate::graph_interface::GraphFeature;
use crate::weights::half_precision::f16_bits_to_f32;

pub const VERIFY_KEYS_PREFIX: &str = "verify_k";
pub const VERIFY_CORRECTED_VALUES_PREFIX: &str = "verify_v_prime";
pub const VERIFY_CUMULATIVE_LOG_DECAYS_PREFIX: &str = "verify_gamma";
pub const VERIFY_CONVOLUTION_SEQUENCE_PREFIX: &str = "verify_conv_seq";

/// Feature names emitted by one DeltaNet layer during `verify_<W>` and read by
/// [`commit_verified_deltanet_chunk_state`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaNetVerifyFeatureNames {
    pub keys: String,
    pub corrected_values: String,
    pub cumulative_log_decays: String,
    pub convolution_sequence: String,
}

impl DeltaNetVerifyFeatureNames {
    #[must_use]
    pub fn for_layer(layer_index: usize) -> Self {
        Self {
            keys: layer_feature_name(VERIFY_KEYS_PREFIX, layer_index),
            corrected_values: layer_feature_name(VERIFY_CORRECTED_VALUES_PREFIX, layer_index),
            cumulative_log_decays: layer_feature_name(
                VERIFY_CUMULATIVE_LOG_DECAYS_PREFIX,
                layer_index,
            ),
            convolution_sequence: layer_feature_name(
                VERIFY_CONVOLUTION_SEQUENCE_PREFIX,
                layer_index,
            ),
        }
    }
}

/// Precomputed verify output and `MLState` feature names for one DeltaNet layer
/// so speculative verification commits perform zero per-round `format!` allocations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaNetLayerCommitNames {
    pub layer_index: usize,
    pub verify: DeltaNetVerifyFeatureNames,
    pub conv_state: String,
    pub rec_state: String,
}

impl DeltaNetLayerCommitNames {
    #[must_use]
    pub fn for_layer(layer_index: usize) -> Self {
        Self {
            layer_index,
            verify: DeltaNetVerifyFeatureNames::for_layer(layer_index),
            conv_state: layer_feature_name(CONVOLUTION_STATE_PREFIX, layer_index),
            rec_state: layer_feature_name(RECURRENT_STATE_PREFIX, layer_index),
        }
    }

    #[must_use]
    pub fn for_chunk_layers(layer_kinds: &[DecoderLayerKind]) -> Vec<Self> {
        layer_kinds
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind == DecoderLayerKind::DeltaNet)
            .map(|(layer_index, _)| Self::for_layer(layer_index))
            .collect()
    }
}

/// Reusable scratch buffers for committing DeltaNet verify intermediates into
/// `CoreMlState` with zero per-round heap allocations.
#[derive(Clone, Debug)]
pub struct DeltaNetCommitScratch {
    conv_window_fp16: Vec<u16>,
    state_decays_f32: Vec<f32>,
    decayed_keys_f32: Vec<f32>,
    v_prime_f32: Vec<f32>,
}

impl DeltaNetCommitScratch {
    #[must_use]
    pub fn new(deltanet_shape: DeltaNetMixerShape, verify_width: usize) -> Self {
        let heads = deltanet_shape.heads;
        let conv_channels = deltanet_shape.convolution_channels();
        let conv_window = deltanet_shape.convolution_window_width();
        Self {
            conv_window_fp16: vec![0_u16; conv_channels * conv_window],
            state_decays_f32: vec![0.0_f32; heads.head_count],
            decayed_keys_f32: vec![0.0_f32; heads.head_count * verify_width * heads.key_dimension],
            v_prime_f32: vec![0.0_f32; heads.head_count * heads.value_dimension * verify_width],
        }
    }
}

/// Appends the four verify intermediate `GraphFeature` descriptors for one
/// DeltaNet layer at `verify_width`.
pub(crate) fn append_deltanet_verify_features(
    features: &mut Vec<GraphFeature>,
    layer_index: usize,
    deltanet_shape: DeltaNetMixerShape,
    verify_width: usize,
) -> Result<(), DecoderLayerError> {
    let names = DeltaNetVerifyFeatureNames::for_layer(layer_index);
    let heads = deltanet_shape.heads;
    features.push(GraphFeature::new(
        &names.keys,
        heads.key_channels(),
        verify_width,
    )?);
    features.push(GraphFeature::new(
        &names.corrected_values,
        heads.value_channels(),
        verify_width,
    )?);
    features.push(GraphFeature::new(
        &names.cumulative_log_decays,
        heads.head_count,
        verify_width,
    )?);
    features.push(GraphFeature::new(
        &names.convolution_sequence,
        deltanet_shape.convolution_channels(),
        deltanet_shape.convolution_window_width() + verify_width,
    )?);
    Ok(())
}

/// Commits the accepted prefix `1..=verify_width` from a completed `verify_<W>`
/// execution into every DeltaNet layer's `conv_state_<L>` and `rec_state_<L>`
/// buffers inside `state`.
pub fn commit_verified_deltanet_chunk_state(
    verify_program: &CoreMlGraphProgram,
    state: &mut CoreMlState,
    deltanet_shape: DeltaNetMixerShape,
    layer_kinds: &[DecoderLayerKind],
    verify_width: usize,
    accepted_count: usize,
    scratch: &mut DeltaNetCommitScratch,
) -> Result<(), CoreMlProgramError> {
    let layer_names = DeltaNetLayerCommitNames::for_chunk_layers(layer_kinds);
    commit_verified_deltanet_chunk_state_with_names(
        verify_program,
        state,
        deltanet_shape,
        &layer_names,
        verify_width,
        accepted_count,
        scratch,
    )
}

/// Zero-allocation hot-path variant of [`commit_verified_deltanet_chunk_state`]
/// using precomputed [`DeltaNetLayerCommitNames`] and direct locked-IOSurface
/// prefix reads (reading only `accepted_count` columns instead of full `verify_width`).
pub fn commit_verified_deltanet_chunk_state_with_names(
    verify_program: &CoreMlGraphProgram,
    state: &mut CoreMlState,
    deltanet_shape: DeltaNetMixerShape,
    layer_commit_names: &[DeltaNetLayerCommitNames],
    verify_width: usize,
    accepted_count: usize,
    scratch: &mut DeltaNetCommitScratch,
) -> Result<(), CoreMlProgramError> {
    if accepted_count == 0 || accepted_count > verify_width {
        return Err(CoreMlProgramError::ElementCountMismatch {
            expected: verify_width,
            actual: accepted_count,
        });
    }
    for names in layer_commit_names {
        commit_single_deltanet_layer(
            verify_program,
            state,
            names,
            deltanet_shape,
            accepted_count,
            scratch,
        )?;
    }
    Ok(())
}

fn commit_single_deltanet_layer(
    verify_program: &CoreMlGraphProgram,
    state: &mut CoreMlState,
    names: &DeltaNetLayerCommitNames,
    deltanet_shape: DeltaNetMixerShape,
    accepted_count: usize,
    scratch: &mut DeltaNetCommitScratch,
) -> Result<(), CoreMlProgramError> {
    let conv_channels = deltanet_shape.convolution_channels();
    let conv_window = deltanet_shape.convolution_window_width();
    {
        let locked_conv = verify_program.lock_output_surface(&names.verify.convolution_sequence)?;
        for channel_index in 0..conv_channels {
            let row = locked_conv.fp16_row(channel_index);
            let dst_start = channel_index * conv_window;
            scratch.conv_window_fp16[dst_start..dst_start + conv_window]
                .copy_from_slice(&row[accepted_count..accepted_count + conv_window]);
        }
    }
    state.write_fp16(&names.conv_state, &scratch.conv_window_fp16)?;

    {
        let locked_keys = verify_program.lock_output_surface(&names.verify.keys)?;
        let locked_v_prime = verify_program.lock_output_surface(&names.verify.corrected_values)?;
        let locked_gamma =
            verify_program.lock_output_surface(&names.verify.cumulative_log_decays)?;
        prepare_recurrent_commit_operands_from_surfaces(
            deltanet_shape.heads,
            accepted_count,
            &locked_keys,
            &locked_v_prime,
            &locked_gamma,
            &mut scratch.state_decays_f32,
            &mut scratch.decayed_keys_f32,
            &mut scratch.v_prime_f32,
        );
    }
    state.commit_deltanet_recurrent_fp16(
        &names.rec_state,
        deltanet_shape.heads.head_count,
        deltanet_shape.heads.value_dimension,
        deltanet_shape.heads.key_dimension,
        accepted_count,
        &scratch.state_decays_f32,
        &scratch.decayed_keys_f32,
        &scratch.v_prime_f32,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prepare_recurrent_commit_operands_from_surfaces(
    heads: GatedDeltaHeads,
    accepted_count: usize,
    locked_keys: &crate::core_ml::LockedOutputSurface<'_>,
    locked_v_prime: &crate::core_ml::LockedOutputSurface<'_>,
    locked_gamma: &crate::core_ml::LockedOutputSurface<'_>,
    state_decays_f32: &mut [f32],
    decayed_keys_f32: &mut [f32],
    v_prime_f32: &mut [f32],
) {
    let key_dim = heads.key_dimension;
    let val_dim = heads.value_dimension;
    let mut token_decays = [0.0_f32; 64];
    for (head_index, state_decay_slot) in state_decays_f32
        .iter_mut()
        .enumerate()
        .take(heads.head_count)
    {
        let gamma_row = locked_gamma.fp16_row(head_index);
        let gamma_final = f16_bits_to_f32(gamma_row[accepted_count - 1]);
        *state_decay_slot = gamma_final.exp();

        let key_dst_offset = head_index * accepted_count * key_dim;
        for (step, decay_slot) in token_decays.iter_mut().enumerate().take(accepted_count) {
            let delta_gamma =
                (gamma_final - f16_bits_to_f32(gamma_row[step])).clamp(LOWEST_LOG_DECAY, 0.0);
            *decay_slot = delta_gamma.exp();
        }
        // Traverse `locked_keys` row-major (`dk` outer, `step` inner) so each
        // IOSurface row is read sequentially once instead of striding across rows.
        for dk in 0..key_dim {
            let key_row = locked_keys.fp16_row(head_index * key_dim + dk);
            for (step, &token_decay) in token_decays.iter().enumerate().take(accepted_count) {
                decayed_keys_f32[key_dst_offset + step * key_dim + dk] =
                    f16_bits_to_f32(key_row[step]) * token_decay;
            }
        }

        let v_dst_offset = head_index * val_dim * accepted_count;
        for dv in 0..val_dim {
            let src_row = locked_v_prime.fp16_row(head_index * val_dim + dv);
            let dst_row = &mut v_prime_f32
                [v_dst_offset + dv * accepted_count..v_dst_offset + (dv + 1) * accepted_count];
            for step in 0..accepted_count {
                dst_row[step] = f16_bits_to_f32(src_row[step]);
            }
        }
    }
}

/// Copies columns `accepted_count .. accepted_count + conv_window` from
/// `[conv_channels, conv_window + verify_width]` into `[conv_channels, conv_window]`.
#[cfg(test)]
pub(crate) fn extract_accepted_convolution_window(
    conv_seq_fp16: &[u16],
    conv_channels: usize,
    conv_window: usize,
    verify_width: usize,
    accepted_count: usize,
    conv_window_out_fp16: &mut [u16],
) {
    let seq_stride = conv_window + verify_width;
    for channel_index in 0..conv_channels {
        let src_start = channel_index * seq_stride + accepted_count;
        let dst_start = channel_index * conv_window;
        conv_window_out_fp16[dst_start..dst_start + conv_window]
            .copy_from_slice(&conv_seq_fp16[src_start..src_start + conv_window]);
    }
}

#[cfg(test)]
#[path = "deltanet_commit_tests.rs"]
mod tests;
