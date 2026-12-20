//! The full-attention mixer of one layer, from the normalized residual stream
//! to the mixer's contribution to it:
//!
//! ```text
//! q g k v = Wqkv R₂ n                 per head: q ← rms_norm(q) · gain_q, k ← rms_norm(k) · gain_k
//! q, k    = rotary(q), rotary(k)      a      = softmax(qᵀk / √D, causal) v
//! mixed   = Wo R_a (a · σ(g))
//! ```
//!
//! The program also returns its own tokens' keys and values, which the caller
//! writes into the context slots a later program reads. The sigmoid is the
//! form of `accurate_activations`.

use super::accurate_activations::accurate_sigmoid;
use super::banked_attention::BankedAttentionContext;
use super::causal_attention::{
    AttentionContext, AttentionOperands, attended_values, attended_values_banked,
};
use super::hadamard_rotation::hadamard_rotated;
use super::layer_error::{DecoderLayerError, expect_length};
use super::layer_shape::{AttentionMixerShape, DecoderLayerShape};
use super::root_mean_square_norm::weighted_root_mean_square_norm;
use super::rotary_position::rotary_applied;
use super::ternary_projection::{amplified_lookup_table_projection, lookup_table_projection};
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::weights::shared_lookup_tables::SharedLookupTables;

const CHANNEL_AXIS: usize = 1;
const HEAD_DIMENSION_AXIS: usize = 2;

/// One layer's mixer weights as the checkpoint holds them, the ternary
/// projections already in lookup-table form.
#[derive(Clone, Copy, Debug)]
pub struct AttentionMixerWeights<'weights> {
    /// `[2·query + 2·key-value channels][hidden]` contraction parts: each
    /// query head's query rows then its gate's, then the keys' rows, then
    /// the values'.
    pub query_key_value: &'weights [SharedLookupTables],
    /// `[head_dimension]`, shared by every query head.
    pub query_norm_gain: &'weights [f32],
    /// `[head_dimension]`, shared by every key head.
    pub key_norm_gain: &'weights [f32],
    /// `[hidden][query channels]` contraction parts.
    pub output_projection: &'weights [SharedLookupTables],
    pub hidden_signs: &'weights [f32],
    /// The rotation in front of the output projection.
    pub attended_signs: &'weights [f32],
}

/// What the mixer reads besides the residual stream.
pub struct AttentionMixerInputs {
    /// `[1, rotary pairs, 1, tokens]`, for the program's own tokens' positions.
    pub rotary_cosines: GraphValue,
    pub rotary_sines: GraphValue,
    /// The earlier tokens, for a program with single-buffer context slots.
    pub context: Option<AttentionContext>,
    /// Multi-bank online FlashAttention context (takes precedence over `context`).
    pub banked_context: Option<BankedAttentionContext>,
}

/// The mixer's contribution, and its tokens' keys and values for the context
/// a later program reads.
pub(crate) struct AttentionMixerOutputs {
    pub(crate) mixed: GraphValue,
    /// `[1, key-value channels, 1, tokens]`, turned to their positions.
    pub(crate) new_keys: GraphValue,
    pub(crate) new_values: GraphValue,
}

/// The stacked projection's output, split.
pub struct AttentionProjections {
    /// `[1, query heads, head_dimension, tokens]`.
    pub queries: GraphValue,
    /// The output gate's pre-activations, `[1, query channels, 1, tokens]`.
    pub output_gate: GraphValue,
    /// `[1, key-value heads, head_dimension, tokens]`.
    pub keys: GraphValue,
    pub values: GraphValue,
}

/// The mixer over `normalized`, the layer's normalized input.
pub(crate) fn attention_mixer(
    graph: &mut MilGraph,
    normalized: &GraphValue,
    inputs: &AttentionMixerInputs,
    weights: &AttentionMixerWeights<'_>,
    shapes: (DecoderLayerShape, AttentionMixerShape),
) -> Result<AttentionMixerOutputs, DecoderLayerError> {
    let (layer_shape, mixer_shape) = shapes;
    let rotated = hadamard_rotated(
        graph,
        normalized,
        weights.hidden_signs,
        layer_shape.rotation_block_size,
    )?;
    let projected = lookup_table_projection(
        graph,
        &rotated,
        "query, gate, key and value",
        weights.query_key_value,
        mixer_shape.projected_channels(),
    )?;
    let projections = split_projections(graph, &projected, mixer_shape)?;
    let queries = positioned_heads(
        graph,
        &projections.queries,
        ("query norm gain", weights.query_norm_gain),
        inputs,
        layer_shape.rms_norm_epsilon,
    )?;
    let keys = positioned_heads(
        graph,
        &projections.keys,
        ("key norm gain", weights.key_norm_gain),
        inputs,
        layer_shape.rms_norm_epsilon,
    )?;
    let operands = AttentionOperands {
        queries: &queries,
        keys: &keys,
        values: &projections.values,
    };
    let attended = match &inputs.banked_context {
        Some(banked) => attended_values_banked(graph, operands, banked, mixer_shape)?,
        None => attended_values(graph, operands, inputs.context.as_ref(), mixer_shape)?,
    };
    let gated = gated_attention(graph, &attended, &projections.output_gate)?;
    let rotated_gated = hadamard_rotated(
        graph,
        &gated,
        weights.attended_signs,
        layer_shape.rotation_block_size,
    )?;
    let mixed = amplified_lookup_table_projection(
        graph,
        &rotated_gated,
        "attention output",
        weights.output_projection,
        layer_shape.hidden_channels,
    )?;
    let token_count = layer_shape.token_count;
    let key_value_columns = [1, mixer_shape.key_value_channels(), 1, token_count];
    Ok(AttentionMixerOutputs {
        mixed,
        new_keys: graph.reshape(&keys, &key_value_columns)?,
        new_values: graph.reshape(&projections.values, &key_value_columns)?,
    })
}

/// Splits `[1, projected channels, 1, tokens]` into queries, gate, keys and values.
pub fn split_projections(
    graph: &mut MilGraph,
    projected: &GraphValue,
    mixer_shape: AttentionMixerShape,
) -> Result<AttentionProjections, DecoderLayerError> {
    let token_count = projected.dimensions()[3];
    let head_dimension = mixer_shape.head_dimension;
    let query_and_gate_channels = 2 * mixer_shape.query_channels();
    let key_value_channels = mixer_shape.key_value_channels();
    let queries_and_gates =
        graph.slice_axis(projected, CHANNEL_AXIS, 0, query_and_gate_channels)?;
    let head_rows = graph.reshape(
        &queries_and_gates,
        &[
            1,
            mixer_shape.query_head_count,
            2 * head_dimension,
            token_count,
        ],
    )?;
    let queries = graph.slice_axis(&head_rows, HEAD_DIMENSION_AXIS, 0, head_dimension)?;
    let head_gates = graph.slice_axis(
        &head_rows,
        HEAD_DIMENSION_AXIS,
        head_dimension,
        head_dimension,
    )?;
    let output_gate = graph.reshape(
        &head_gates,
        &[1, mixer_shape.query_channels(), 1, token_count],
    )?;
    let key_value_heads = [
        1,
        mixer_shape.key_value_head_count,
        head_dimension,
        token_count,
    ];
    let keys = graph.slice_axis(
        projected,
        CHANNEL_AXIS,
        query_and_gate_channels,
        key_value_channels,
    )?;
    let values = graph.slice_axis(
        projected,
        CHANNEL_AXIS,
        query_and_gate_channels + key_value_channels,
        key_value_channels,
    )?;
    Ok(AttentionProjections {
        queries,
        output_gate,
        keys: graph.reshape(&keys, &key_value_heads)?,
        values: graph.reshape(&values, &key_value_heads)?,
    })
}

/// `[1, heads, head_dimension, tokens]` normalized over each head's
/// dimensions, times the gain, then turned to the tokens' positions.
fn positioned_heads(
    graph: &mut MilGraph,
    heads: &GraphValue,
    (gain_name, gain): (&'static str, &[f32]),
    inputs: &AttentionMixerInputs,
    epsilon: f32,
) -> Result<GraphValue, DecoderLayerError> {
    expect_length(gain_name, gain, heads.dimensions()[HEAD_DIMENSION_AXIS])?;
    let normalized =
        weighted_root_mean_square_norm(graph, heads, HEAD_DIMENSION_AXIS, gain, epsilon)?;
    rotary_applied(
        graph,
        &normalized,
        &inputs.rotary_cosines,
        &inputs.rotary_sines,
    )
}

/// `a · σ(g)`: the attended values through the output gate.
pub fn gated_attention(
    graph: &mut MilGraph,
    attended: &GraphValue,
    output_gate: &GraphValue,
) -> Result<GraphValue, DecoderLayerError> {
    let gate = accurate_sigmoid(graph, output_gate)?;
    Ok(graph.binary(BinaryOperation::Multiply, attended, &gate)?)
}

#[cfg(test)]
#[path = "attention_mixer_tests.rs"]
mod tests;
