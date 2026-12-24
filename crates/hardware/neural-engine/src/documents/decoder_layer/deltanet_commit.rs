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

/// Reusable scratch buffers for committing DeltaNet verify intermediates into
/// `CoreMlState` with zero per-round heap allocations.
#[derive(Clone, Debug)]
pub struct DeltaNetCommitScratch {
    keys_fp16: Vec<u16>,
    v_prime_fp16: Vec<u16>,
    gamma_fp16: Vec<u16>,
    conv_seq_fp16: Vec<u16>,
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
            keys_fp16: vec![0_u16; heads.key_channels() * verify_width],
            v_prime_fp16: vec![0_u16; heads.value_channels() * verify_width],
            gamma_fp16: vec![0_u16; heads.head_count * verify_width],
            conv_seq_fp16: vec![0_u16; conv_channels * (conv_window + verify_width)],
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
    if accepted_count == 0 || accepted_count > verify_width {
        return Err(CoreMlProgramError::ElementCountMismatch {
            expected: verify_width,
            actual: accepted_count,
        });
    }
    for (layer_index, kind) in layer_kinds.iter().enumerate() {
        if *kind != DecoderLayerKind::DeltaNet {
            continue;
        }
        commit_single_deltanet_layer(
            verify_program,
            state,
            layer_index,
            deltanet_shape,
            verify_width,
            accepted_count,
            scratch,
        )?;
    }
    Ok(())
}

fn commit_single_deltanet_layer(
    verify_program: &CoreMlGraphProgram,
    state: &mut CoreMlState,
    layer_index: usize,
    deltanet_shape: DeltaNetMixerShape,
    verify_width: usize,
    accepted_count: usize,
    scratch: &mut DeltaNetCommitScratch,
) -> Result<(), CoreMlProgramError> {
    let names = DeltaNetVerifyFeatureNames::for_layer(layer_index);
    verify_program.read_output(&names.keys, &mut scratch.keys_fp16)?;
    verify_program.read_output(&names.corrected_values, &mut scratch.v_prime_fp16)?;
    verify_program.read_output(&names.cumulative_log_decays, &mut scratch.gamma_fp16)?;
    verify_program.read_output(&names.convolution_sequence, &mut scratch.conv_seq_fp16)?;

    let conv_channels = deltanet_shape.convolution_channels();
    let conv_window = deltanet_shape.convolution_window_width();
    extract_accepted_convolution_window(
        &scratch.conv_seq_fp16,
        conv_channels,
        conv_window,
        verify_width,
        accepted_count,
        &mut scratch.conv_window_fp16,
    );
    let conv_state_name = layer_feature_name(CONVOLUTION_STATE_PREFIX, layer_index);
    state.write_fp16(&conv_state_name, &scratch.conv_window_fp16)?;

    let rec_state_name = layer_feature_name(RECURRENT_STATE_PREFIX, layer_index);
    prepare_recurrent_commit_operands(
        deltanet_shape.heads,
        verify_width,
        accepted_count,
        &scratch.keys_fp16,
        &scratch.v_prime_fp16,
        &scratch.gamma_fp16,
        &mut scratch.state_decays_f32,
        &mut scratch.decayed_keys_f32,
        &mut scratch.v_prime_f32,
    );
    state.commit_deltanet_recurrent_fp16(
        &rec_state_name,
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

/// Converts the small `[heads, dim, verify_width]` fp16 verify intermediates
/// into packed f32 operands for in-place NEON recurrent state update.
#[allow(clippy::too_many_arguments)]
fn prepare_recurrent_commit_operands(
    heads: GatedDeltaHeads,
    verify_width: usize,
    accepted_count: usize,
    keys_fp16: &[u16],
    v_prime_fp16: &[u16],
    gamma_fp16: &[u16],
    state_decays_f32: &mut [f32],
    decayed_keys_f32: &mut [f32],
    v_prime_f32: &mut [f32],
) {
    let key_dim = heads.key_dimension;
    let val_dim = heads.value_dimension;
    for head_index in 0..heads.head_count {
        let gamma_row = &gamma_fp16[head_index * verify_width..(head_index + 1) * verify_width];
        let gamma_final = f16_bits_to_f32(gamma_row[accepted_count - 1]);
        state_decays_f32[head_index] = gamma_final.exp();

        let key_src_offset = head_index * key_dim * verify_width;
        let key_dst_offset = head_index * accepted_count * key_dim;
        for step in 0..accepted_count {
            let delta_gamma =
                (gamma_final - f16_bits_to_f32(gamma_row[step])).clamp(LOWEST_LOG_DECAY, 0.0);
            let token_decay = delta_gamma.exp();
            let dst_row = &mut decayed_keys_f32
                [key_dst_offset + step * key_dim..key_dst_offset + (step + 1) * key_dim];
            for dk in 0..key_dim {
                let k_bits = keys_fp16[key_src_offset + dk * verify_width + step];
                dst_row[dk] = f16_bits_to_f32(k_bits) * token_decay;
            }
        }

        let v_src_offset = head_index * val_dim * verify_width;
        let v_dst_offset = head_index * val_dim * accepted_count;
        for dv in 0..val_dim {
            let src_row = &v_prime_fp16[v_src_offset + dv * verify_width..];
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
