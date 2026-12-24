//! The Gated DeltaNet mixer of one layer, from the normalized residual stream
//! to the mixer's contribution to it:
//!
//! ```text
//! q k v z = Wqkvz R₂ n          β = σ(Wb n)       log g = −exp(A_log) · softplus(Wa n + dt_bias)
//! q k v   = silu(causal_conv(q k v))               per head: q ← q/(√Dk ‖q‖), k ← k/‖k‖
//! o       = recurrence(q, k, v, log g, β)
//! mixed   = Wo R_v (rms_norm_head(o) · gain · silu(z))
//! ```
//!
//! That is the model. The program computes the same `mixed` from larger
//! numbers: the recurrence reads unit-length queries and amplified values,
//! and the head norm after it absorbs the factor (see `recurrence_gain`).
//! SiLU, sigmoid and softplus are the forms of `accurate_activations`.
//!
//! The convolution reads the last `kernel − 1` tokens before the program's
//! first token from an input, and hands the program's own last ones on, so a
//! prompt read in several programs, or a reply token after it, convolves as
//! one sequence would.

use super::accurate_activations::{accurate_sigmoid, accurate_silu, accurate_softplus};
use super::hadamard_rotation::hadamard_rotated;
use super::layer_error::{DecoderLayerError, expect_length};
use super::layer_shape::{DecoderLayerShape, DeltaNetMixerShape};
use super::root_mean_square_norm::{root_mean_square_normalized, weighted_root_mean_square_norm};
use super::ternary_projection::{
    amplified_lookup_table_projection, dense_projection, lookup_table_projection,
};
use crate::documents::gated_delta_chunked::chunked_gated_delta;
use crate::documents::gated_delta_layout::{
    GatedDeltaChunking, GatedDeltaGraphInputs, GatedDeltaHeads, GatedDeltaRecurrence,
};
use crate::documents::gated_delta_step::single_token_gated_delta;
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::weights::half_precision::f32_slice_to_f16_bits;
use crate::weights::shared_lookup_tables::SharedLookupTables;

const CHANNEL_AXIS: usize = 1;
/// The recurrence reads values this many times the model's. A power of two.
pub const VALUE_GAIN: f32 = 16.0;
const HEAD_DIMENSION_AXIS: usize = 2;
const TOKEN_AXIS: usize = 3;

/// One layer's mixer weights as the checkpoint holds them, the ternary
/// projections already in lookup-table form.
#[derive(Clone, Copy, Debug)]
pub struct DeltaNetMixerWeights<'weights> {
    /// `[2·key + 2·value channels][hidden]` contraction parts: the queries',
    /// keys' and values' rows, then the output gate's.
    pub query_key_value_and_gate: &'weights [SharedLookupTables],
    /// `[heads][hidden]`, read without rotation.
    pub update_logit_weight: &'weights [f32],
    /// `[heads][hidden]`, read without rotation.
    pub decay_input_weight: &'weights [f32],
    /// `A_log`, `[heads]`.
    pub decay_rate_logarithm: &'weights [f32],
    /// `dt_bias`, `[heads]`.
    pub decay_interval_bias: &'weights [f32],
    /// `[convolution channels][kernel width]`.
    pub convolution_weight: &'weights [f32],
    /// `[value_dimension]`, shared by every head.
    pub head_norm_gain: &'weights [f32],
    /// `[hidden][value channels]` contraction parts.
    pub output_projection: &'weights [SharedLookupTables],
    pub hidden_signs: &'weights [f32],
    pub value_signs: &'weights [f32],
}

/// What the mixer continues from.
pub struct DeltaNetMixerState {
    /// `[1, convolution channels, 1, kernel − 1]`.
    pub convolution_window: GraphValue,
    /// `[1, value channels, 1, key_dimension]`.
    pub recurrent_state: GraphValue,
}

/// Intermediates emitted by a DeltaNet layer during speculative `verify_<W>`
/// so `commit_delta_<W>` can commit any accepted prefix `1..=W` without
/// re-running the layer.
pub(crate) struct DeltaNetVerifyIntermediates {
    pub(crate) keys: GraphValue,
    pub(crate) corrected_values: GraphValue,
    pub(crate) cumulative_log_decays: GraphValue,
    pub(crate) convolution_sequence: GraphValue,
}

/// The mixer's contribution and the state the next program continues from.
pub(crate) struct DeltaNetMixerOutputs {
    pub(crate) mixed: GraphValue,
    /// The recurrence's channel-major outputs, before the gated norm.
    pub(crate) recurrence_outputs: GraphValue,
    /// What the recurrence read, for a program that reports its stages.
    pub(crate) recurrence_inputs: GatedDeltaGraphInputs,
    pub(crate) next_convolution_window: GraphValue,
    pub(crate) final_state: GraphValue,
    pub(crate) verify_intermediates: Option<DeltaNetVerifyIntermediates>,
}

/// The mixer over `normalized`, the layer's normalized input.
pub(crate) fn deltanet_mixer(
    graph: &mut MilGraph,
    normalized: &GraphValue,
    state: &DeltaNetMixerState,
    weights: &DeltaNetMixerWeights<'_>,
    shapes: (DecoderLayerShape, DeltaNetMixerShape),
) -> Result<DeltaNetMixerOutputs, DecoderLayerError> {
    let (layer_shape, mixer_shape) = shapes;
    let heads = mixer_shape.heads;
    let key_head_repeat_factor = mixer_shape.key_head_repeat_factor()?;
    let rotated = hadamard_rotated(
        graph,
        normalized,
        weights.hidden_signs,
        layer_shape.rotation_block_size,
    )?;
    let convolution_channels = mixer_shape.convolution_channels();
    let projected = lookup_table_projection(
        graph,
        &rotated,
        "query, key, value and gate",
        weights.query_key_value_and_gate,
        convolution_channels + heads.value_channels(),
    )?;
    let mixed_inputs = graph.slice_axis(&projected, CHANNEL_AXIS, 0, convolution_channels)?;
    let output_gate = graph.slice_axis(
        &projected,
        CHANNEL_AXIS,
        convolution_channels,
        heads.value_channels(),
    )?;
    let convolved = causal_convolution(
        graph,
        &mixed_inputs,
        &state.convolution_window,
        weights.convolution_weight,
        mixer_shape,
    )?;
    let (update_rates, log_decays) =
        update_rates_and_log_decays(graph, normalized, weights, heads)?;
    let epsilon = layer_shape.rms_norm_epsilon;
    let key_dimension = heads.key_dimension as f32;
    let recurrence_inputs = GatedDeltaGraphInputs {
        // Unit length: `√D` times the model's query, see `recurrence_gain`.
        queries: normalized_and_expanded_key_heads(
            graph,
            &convolved.queries,
            mixer_shape,
            key_head_repeat_factor,
            (1.0 / key_dimension.sqrt(), epsilon),
        )?,
        keys: normalized_and_expanded_key_heads(
            graph,
            &convolved.keys,
            mixer_shape,
            key_head_repeat_factor,
            (1.0 / key_dimension.sqrt(), epsilon),
        )?,
        values: graph.scale(&convolved.values, VALUE_GAIN)?,
        log_decays,
        update_rates,
        initial_state: state.recurrent_state.clone(),
    };
    let recurrence = run_recurrence(graph, &recurrence_inputs, layer_shape, mixer_shape)?;
    let mixed = gated_output(
        graph,
        &recurrence.channel_major_outputs,
        &output_gate,
        weights,
        shapes,
    )?;
    let verify_intermediates =
        recurrence
            .verify_intermediates
            .map(|intermediates| DeltaNetVerifyIntermediates {
                keys: intermediates.keys_channel_major,
                corrected_values: intermediates.corrected_values_channel_major,
                cumulative_log_decays: intermediates.cumulative_log_decays,
                convolution_sequence: convolved.window_and_tokens,
            });
    Ok(DeltaNetMixerOutputs {
        mixed,
        recurrence_outputs: recurrence.channel_major_outputs,
        recurrence_inputs,
        next_convolution_window: convolved.next_window,
        final_state: recurrence.final_state,
        verify_intermediates,
    })
}

/// How many times the model's own the recurrence's outputs and state are.
///
/// The recurrence is linear in the queries and in the values, and the Neural
/// Engine drops any product below fp16's smallest normal value, `6.1e-5`. The
/// model's queries have length `1/√D` (elements near `0.008`) and a quiet
/// head's values are near `0.05`, so state-times-query products fell under
/// that floor: measured alone on Bonsai 2B layer 0, the quiet heads' outputs
/// were up to 13 % off. With unit-length queries (`√D` times larger) and
/// values `VALUE_GAIN` times larger every head is within `0.2 %`, most within
/// `0.05 %` (issue #2900, rung 3). The state a program hands on carries
/// `VALUE_GAIN`, so every program of a layer must use the same one.
pub fn recurrence_gain(heads: GatedDeltaHeads) -> f32 {
    (heads.key_dimension as f32).sqrt() * VALUE_GAIN
}

/// The convolution's output, split, and the window the next program reads.
pub struct ConvolvedInputs {
    pub queries: GraphValue,
    pub keys: GraphValue,
    pub values: GraphValue,
    pub next_window: GraphValue,
    pub window_and_tokens: GraphValue,
}

/// `silu` of the causal depthwise convolution over the window and the tokens.
/// `convolution_window` holds the `kernel − 1` tokens before the first one,
/// `convolution_weight` is `[convolution channels][kernel width]`.
pub fn causal_convolution(
    graph: &mut MilGraph,
    mixed_inputs: &GraphValue,
    convolution_window: &GraphValue,
    convolution_weight: &[f32],
    mixer_shape: DeltaNetMixerShape,
) -> Result<ConvolvedInputs, DecoderLayerError> {
    let channels = mixer_shape.convolution_channels();
    let kernel_width = mixer_shape.convolution_kernel_width;
    expect_length("convolution", convolution_weight, channels * kernel_width)?;
    let token_count = mixed_inputs.dimensions()[TOKEN_AXIS];
    let window_and_tokens = graph.concat(&[convolution_window, mixed_inputs], TOKEN_AXIS)?;
    let next_window = graph.slice_axis(
        &window_and_tokens,
        TOKEN_AXIS,
        token_count,
        mixer_shape.convolution_window_width(),
    )?;
    let depthwise_taps = graph.fp16_constant(
        &[channels, 1, 1, kernel_width],
        &f32_slice_to_f16_bits(convolution_weight),
    )?;
    let convolved =
        graph.convolution(&window_and_tokens, &depthwise_taps, [0, 0, 0, 0], channels)?;
    let activated = accurate_silu(graph, &convolved)?;
    let key_channels = mixer_shape.convolution_key_channels();
    Ok(ConvolvedInputs {
        queries: graph.slice_axis(&activated, CHANNEL_AXIS, 0, key_channels)?,
        keys: graph.slice_axis(&activated, CHANNEL_AXIS, key_channels, key_channels)?,
        values: graph.slice_axis(
            &activated,
            CHANNEL_AXIS,
            2 * key_channels,
            mixer_shape.heads.value_channels(),
        )?,
        next_window,
        window_and_tokens,
    })
}

/// Each head's vector over its own RMS, times `scale`: `scale · √D · x/‖x‖`.
/// The layer's query scale `1/D` and key scale `1/√D` make these
/// `x/(√D ‖x‖)` and `x/‖x‖`, the model's L2 normalizations.
pub fn normalized_heads(
    graph: &mut MilGraph,
    channel_major: &GraphValue,
    heads: GatedDeltaHeads,
    scale_and_epsilon: (f32, f32),
) -> Result<GraphValue, DecoderLayerError> {
    let (scale, epsilon) = scale_and_epsilon;
    let token_count = channel_major.dimensions()[TOKEN_AXIS];
    let per_head = graph.reshape(
        channel_major,
        &[1, heads.head_count, heads.key_dimension, token_count],
    )?;
    let normalized = root_mean_square_normalized(graph, &per_head, HEAD_DIMENSION_AXIS, epsilon)?;
    let scaled = graph.scale(&normalized, scale)?;
    Ok(graph.reshape(&scaled, &[1, heads.key_channels(), 1, token_count])?)
}

/// Normalizes each projected key/query head (`key_head_count`) and repeats
/// each head `repeat_factor` times in place (`[k0, k0, k1, k1, ...]`, matching
/// Qwen3.5's grouped `gdn_v_grouped` layout) when `value_head_count > key_head_count`.
fn normalized_and_expanded_key_heads(
    graph: &mut MilGraph,
    channel_major: &GraphValue,
    mixer_shape: DeltaNetMixerShape,
    repeat_factor: usize,
    scale_and_epsilon: (f32, f32),
) -> Result<GraphValue, DecoderLayerError> {
    let heads = mixer_shape.heads;
    if repeat_factor == 1 {
        return normalized_heads(graph, channel_major, heads, scale_and_epsilon);
    }
    let (scale, epsilon) = scale_and_epsilon;
    let token_count = channel_major.dimensions()[TOKEN_AXIS];
    let per_key_head = graph.reshape(
        channel_major,
        &[
            1,
            mixer_shape.key_head_count,
            heads.key_dimension,
            token_count,
        ],
    )?;
    let normalized =
        root_mean_square_normalized(graph, &per_key_head, HEAD_DIMENSION_AXIS, epsilon)?;
    let scaled = graph.scale(&normalized, scale)?;
    let grouped = graph.reshape(
        &scaled,
        &[
            mixer_shape.key_head_count,
            1,
            heads.key_dimension,
            token_count,
        ],
    )?;
    let repeated_parts = vec![&grouped; repeat_factor];
    let repeated = graph.concat(&repeated_parts, 1)?;
    Ok(graph.reshape(&repeated, &[1, heads.key_channels(), 1, token_count])?)
}

/// `β = σ(Wb n)` and `log g = −exp(A_log) · softplus(Wa n + dt_bias)`, each
/// `[1, heads, 1, tokens]`.
pub fn update_rates_and_log_decays(
    graph: &mut MilGraph,
    normalized: &GraphValue,
    weights: &DeltaNetMixerWeights<'_>,
    heads: GatedDeltaHeads,
) -> Result<(GraphValue, GraphValue), DecoderLayerError> {
    let head_count = heads.head_count;
    let update_logits = dense_projection(
        graph,
        normalized,
        "update logits",
        weights.update_logit_weight,
        head_count,
    )?;
    let update_rates = accurate_sigmoid(graph, &update_logits)?;
    let decay_inputs = dense_projection(
        graph,
        normalized,
        "decay inputs",
        weights.decay_input_weight,
        head_count,
    )?;
    expect_length(
        "decay interval bias",
        weights.decay_interval_bias,
        head_count,
    )?;
    expect_length(
        "decay rate logarithm",
        weights.decay_rate_logarithm,
        head_count,
    )?;
    let interval_bias = graph.fp16_constant(
        &[1, head_count, 1, 1],
        &f32_slice_to_f16_bits(weights.decay_interval_bias),
    )?;
    // `−exp(A_log)` is a constant of the checkpoint, so it is computed once
    // here in fp32 rather than on every run.
    let mut negative_decay_rates = Vec::with_capacity(head_count);
    for decay_rate_logarithm in weights.decay_rate_logarithm {
        negative_decay_rates.push(-decay_rate_logarithm.exp());
    }
    let decay_rates = graph.fp16_constant(
        &[1, head_count, 1, 1],
        &f32_slice_to_f16_bits(&negative_decay_rates),
    )?;
    let biased = graph.binary(BinaryOperation::Add, &decay_inputs, &interval_bias)?;
    let intervals = accurate_softplus(graph, &biased)?;
    let log_decays = graph.binary(BinaryOperation::Multiply, &intervals, &decay_rates)?;
    Ok((update_rates, log_decays))
}

/// The chunked recurrence for a prompt, the one-token step for a reply.
fn run_recurrence(
    graph: &mut MilGraph,
    inputs: &GatedDeltaGraphInputs,
    layer_shape: DecoderLayerShape,
    mixer_shape: DeltaNetMixerShape,
) -> Result<GatedDeltaRecurrence, DecoderLayerError> {
    let token_count = layer_shape.token_count;
    if token_count == 1 {
        return Ok(single_token_gated_delta(graph, inputs, mixer_shape.heads)?);
    }
    let chunk_token_count = mixer_shape.recurrence_chunk_token_count;
    if chunk_token_count == 0 || !token_count.is_multiple_of(chunk_token_count) {
        return Err(DecoderLayerError::TokensNotWholeChunks {
            token_count,
            chunk_token_count,
        });
    }
    let chunking = GatedDeltaChunking::new(
        mixer_shape.heads,
        chunk_token_count,
        token_count / chunk_token_count,
    )?;
    Ok(chunked_gated_delta(graph, inputs, chunking)?)
}

/// `Wo R_v (rms_norm_head(o) · gain · silu(z))`.
fn gated_output(
    graph: &mut MilGraph,
    recurrence_outputs: &GraphValue,
    output_gate: &GraphValue,
    weights: &DeltaNetMixerWeights<'_>,
    shapes: (DecoderLayerShape, DeltaNetMixerShape),
) -> Result<GraphValue, DecoderLayerError> {
    let (layer_shape, mixer_shape) = shapes;
    // The norm undoes the recurrence's gain: `rms_norm` of `c · o` with
    // `ε · c²` is `rms_norm` of `o` with `ε`.
    let gain = recurrence_gain(mixer_shape.heads);
    let gated = gated_head_norm(
        graph,
        recurrence_outputs,
        output_gate,
        weights.head_norm_gain,
        (
            mixer_shape.heads,
            layer_shape.rms_norm_epsilon * gain * gain,
        ),
    )?;
    let rotated = hadamard_rotated(
        graph,
        &gated,
        weights.value_signs,
        layer_shape.rotation_block_size,
    )?;
    amplified_lookup_table_projection(
        graph,
        &rotated,
        "output projection",
        weights.output_projection,
        layer_shape.hidden_channels,
    )
}

/// `rms_norm_head(o) · gain · silu(z)`, channel-major.
pub fn gated_head_norm(
    graph: &mut MilGraph,
    recurrence_outputs: &GraphValue,
    output_gate: &GraphValue,
    head_norm_gain: &[f32],
    heads_and_epsilon: (GatedDeltaHeads, f32),
) -> Result<GraphValue, DecoderLayerError> {
    let (heads, epsilon) = heads_and_epsilon;
    let token_count = recurrence_outputs.dimensions()[TOKEN_AXIS];
    let per_head = graph.reshape(
        recurrence_outputs,
        &[1, heads.head_count, heads.value_dimension, token_count],
    )?;
    let normalized = weighted_root_mean_square_norm(
        graph,
        &per_head,
        HEAD_DIMENSION_AXIS,
        head_norm_gain,
        epsilon,
    )?;
    let channel_major = graph.reshape(&normalized, &[1, heads.value_channels(), 1, token_count])?;
    let activated_gate = accurate_silu(graph, output_gate)?;
    Ok(graph.binary(BinaryOperation::Multiply, &channel_major, &activated_gate)?)
}

#[cfg(test)]
#[path = "deltanet_mixer_tests.rs"]
mod tests;
