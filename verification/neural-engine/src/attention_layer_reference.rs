//! One full-attention decoder layer of a Prism ternary checkpoint in exact
//! fp32, stage by stage (issue #2900):
//!
//! ```text
//! q g k v = Wqkv R₂ n                 per head: q ← rms_norm(q) · gain_q, k ← rms_norm(k) · gain_k
//! q, k    = rotary(q), rotary(k)      a      = softmax(qᵀk / √D, causal) v
//! mixed   = Wo R_a (a · σ(g))
//! ```
//!
//! Like `deltanet_layer_reference` it is the yardstick between the GPU engine
//! and a Neural Engine program. Every tensor is channel-major
//! `[channels][tokens]`, a head's dimensions side by side.

use thiserror::Error;

use crate::deltanet_layer_reference::{
    DeltaNetLayerReferenceError, DeltaNetLayerReferenceShape, MlpReferenceWeights,
    channel_rms_norm, elementwise_sum, hadamard_rotated, mlp_residual, per_head_rms_norm, project,
};

/// The layer's sizes and the tokens one run reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionLayerReferenceShape {
    pub hidden_channels: usize,
    pub intermediate_channels: usize,
    pub query_head_count: usize,
    /// Fewer than the query heads: each key-value head serves a group of them.
    pub key_value_head_count: usize,
    pub head_dimension: usize,
    /// How many leading dimensions of a head the rotary embedding turns.
    pub rotary_dimension: usize,
    pub rotary_base: f32,
    pub rotation_block_size: usize,
    pub rms_norm_epsilon: f32,
    pub token_count: usize,
}

impl AttentionLayerReferenceShape {
    /// Channels of the queries, and of their output gate.
    #[must_use]
    pub fn query_channels(&self) -> usize {
        self.head_dimension * self.query_head_count
    }

    /// Channels of the keys, and of the values.
    #[must_use]
    pub fn key_value_channels(&self) -> usize {
        self.head_dimension * self.key_value_head_count
    }

    /// The sizes the norm, rotation, projection and MLP helpers read, with a
    /// head being one attention head of `head_count` of them.
    #[must_use]
    pub fn helper_shape(&self, head_count: usize) -> DeltaNetLayerReferenceShape {
        DeltaNetLayerReferenceShape {
            hidden_channels: self.hidden_channels,
            intermediate_channels: self.intermediate_channels,
            head_count,
            head_dimension: self.head_dimension,
            convolution_kernel_width: 1,
            rotation_block_size: self.rotation_block_size,
            rms_norm_epsilon: self.rms_norm_epsilon,
            token_count: self.token_count,
        }
    }
}

/// Every weight, each projection dense and row-major `[outputs][inputs]` in
/// the rotated basis the checkpoint stores it in.
#[derive(Clone, Copy, Debug)]
pub struct AttentionLayerReferenceWeights<'weights> {
    pub input_norm_gain: &'weights [f32],
    /// Each query head's `head_dimension` query rows then its gate's, then
    /// the keys' rows, then the values'.
    pub query_key_value: &'weights [f32],
    /// `[head_dimension]`, shared by every query head.
    pub query_norm_gain: &'weights [f32],
    /// `[head_dimension]`, shared by every key head.
    pub key_norm_gain: &'weights [f32],
    pub output_projection: &'weights [f32],
    pub hidden_signs: &'weights [f32],
    /// The rotation in front of the output projection.
    pub attended_signs: &'weights [f32],
    pub mlp: MlpReferenceWeights<'weights>,
}

/// What the stacked projection holds once split.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionProjections {
    /// `[query heads · head_dimension][tokens]`.
    pub queries: Vec<f32>,
    /// The output gate's pre-activations, laid out like the queries.
    pub output_gate: Vec<f32>,
    /// `[key-value heads · head_dimension][tokens]`.
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

/// The layer's values in the order it computes them.
#[derive(Clone, Debug)]
pub struct AttentionLayerStages {
    pub normalized: Vec<f32>,
    /// Queries and keys normalized and turned to their positions, ready for
    /// the dot products; the gate and the values as projected.
    pub attention_inputs: AttentionProjections,
    /// The attended values, before the output gate.
    pub attended: Vec<f32>,
    pub mixed: Vec<f32>,
    pub mixer_residual: Vec<f32>,
    pub layer_outputs: Vec<f32>,
}

#[derive(Debug, Error)]
pub enum AttentionLayerReferenceError {
    #[error(transparent)]
    Layer(#[from] DeltaNetLayerReferenceError),
    #[error("the {tensor_name} hold {actual} values where the shape needs {expected}")]
    TensorLength {
        tensor_name: &'static str,
        expected: usize,
        actual: usize,
    },
}

/// Runs the layer over channel-major `hidden_states` with no earlier tokens:
/// the first token sits at position 0.
pub fn attention_layer_reference(
    shape: AttentionLayerReferenceShape,
    weights: &AttentionLayerReferenceWeights<'_>,
    hidden_states: &[f32],
) -> Result<AttentionLayerStages, AttentionLayerReferenceError> {
    expect_values(
        "hidden states",
        hidden_states,
        shape.hidden_channels * shape.token_count,
    )?;
    let helper_shape = shape.helper_shape(shape.query_head_count);
    let normalized = channel_rms_norm(hidden_states, weights.input_norm_gain, helper_shape);
    let attention_inputs = attention_inputs(&normalized, weights, shape)?;
    let attended = causal_attention(
        &attention_inputs.queries,
        &attention_inputs.keys,
        &attention_inputs.values,
        shape,
    )?;
    let mixed = attention_mixer_output(&attended, &attention_inputs.output_gate, weights, shape)?;
    let mixer_residual = elementwise_sum(hidden_states, &mixed);
    let layer_outputs = mlp_residual(&mixer_residual, &weights.mlp, helper_shape)?;
    Ok(AttentionLayerStages {
        normalized,
        attention_inputs,
        attended,
        mixed,
        mixer_residual,
        layer_outputs,
    })
}

/// Rotation, projection, head norms and rotary positions from position 0.
fn attention_inputs(
    normalized: &[f32],
    weights: &AttentionLayerReferenceWeights<'_>,
    shape: AttentionLayerReferenceShape,
) -> Result<AttentionProjections, AttentionLayerReferenceError> {
    let rotated = hadamard_rotated(
        normalized,
        weights.hidden_signs,
        shape.rotation_block_size,
        shape.token_count,
    );
    let projected = project(
        weights.query_key_value,
        &rotated,
        2 * (shape.query_channels() + shape.key_value_channels()),
        shape.helper_shape(shape.query_head_count),
    )?;
    let projections = split_projections(&projected, shape)?;
    let normalized_queries = per_head_rms_norm(
        &projections.queries,
        weights.query_norm_gain,
        shape.helper_shape(shape.query_head_count),
    );
    let normalized_keys = per_head_rms_norm(
        &projections.keys,
        weights.key_norm_gain,
        shape.helper_shape(shape.key_value_head_count),
    );
    Ok(AttentionProjections {
        queries: rotary_applied(&normalized_queries, 0, shape),
        keys: rotary_applied(&normalized_keys, 0, shape),
        output_gate: projections.output_gate,
        values: projections.values,
    })
}

/// Splits the stacked projection's `[rows][tokens]` output into its four parts.
pub fn split_projections(
    projected: &[f32],
    shape: AttentionLayerReferenceShape,
) -> Result<AttentionProjections, AttentionLayerReferenceError> {
    let token_count = shape.token_count;
    expect_values(
        "projected queries, gates, keys and values",
        projected,
        2 * (shape.query_channels() + shape.key_value_channels()) * token_count,
    )?;
    let head_values = shape.head_dimension * token_count;
    let (queries_and_gates, keys_and_values) =
        projected.split_at(2 * shape.query_channels() * token_count);
    let mut queries = Vec::with_capacity(queries_and_gates.len() / 2);
    let mut output_gate = Vec::with_capacity(queries_and_gates.len() / 2);
    for head_rows in queries_and_gates.chunks_exact(2 * head_values) {
        let (head_queries, head_gate) = head_rows.split_at(head_values);
        queries.extend_from_slice(head_queries);
        output_gate.extend_from_slice(head_gate);
    }
    let (keys, values) = keys_and_values.split_at(shape.key_value_channels() * token_count);
    Ok(AttentionProjections {
        queries,
        output_gate,
        keys: keys.to_vec(),
        values: values.to_vec(),
    })
}

/// The rotary position embedding as MLX applies it to Qwen 3.5: in every
/// head, dimension `i` of the first `R/2` pairs with dimension `i + R/2`, and
/// the pair turns by `position · base^(−2i/R)`. Dimensions past `R` pass
/// through. Token `t` sits at `first_position + t`.
pub fn rotary_applied(
    channel_major: &[f32],
    first_position: usize,
    shape: AttentionLayerReferenceShape,
) -> Vec<f32> {
    let token_count = shape.token_count;
    let pair_count = shape.rotary_dimension / 2;
    let mut turned = channel_major.to_vec();
    for (head_index, head_values) in channel_major
        .chunks_exact(shape.head_dimension * token_count)
        .enumerate()
    {
        let head_start = head_index * shape.head_dimension * token_count;
        for pair_index in 0..pair_count {
            let inverse_frequency =
                f64::from(shape.rotary_base).powf(-(pair_index as f64) / pair_count as f64);
            for token_index in 0..token_count {
                let angle = (first_position + token_index) as f64 * inverse_frequency;
                let first = f64::from(head_values[pair_index * token_count + token_index]);
                let second =
                    f64::from(head_values[(pair_index + pair_count) * token_count + token_index]);
                turned[head_start + pair_index * token_count + token_index] =
                    (first * angle.cos() - second * angle.sin()) as f32;
                turned[head_start + (pair_index + pair_count) * token_count + token_index] =
                    (first * angle.sin() + second * angle.cos()) as f32;
            }
        }
    }
    turned
}

/// `softmax(qᵀk / √D) v` per query head, each query reading the keys up to
/// its own token. The queries are the last `shape.token_count` tokens of the
/// keys' sequence, so keys and values may hold earlier tokens as well. Query
/// head `h` reads key-value head `h / (query heads / key-value heads)`.
pub fn causal_attention(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    shape: AttentionLayerReferenceShape,
) -> Result<Vec<f32>, AttentionLayerReferenceError> {
    let query_token_count = shape.token_count;
    expect_values(
        "queries",
        queries,
        shape.query_channels() * query_token_count,
    )?;
    let key_token_count = keys.len() / shape.key_value_channels().max(1);
    if key_token_count < query_token_count {
        return Err(AttentionLayerReferenceError::TensorLength {
            tensor_name: "keys",
            expected: shape.key_value_channels() * query_token_count,
            actual: keys.len(),
        });
    }
    expect_values(
        "values",
        values,
        shape.key_value_channels() * key_token_count,
    )?;
    let queries_per_group = shape.query_head_count / shape.key_value_head_count;
    let mut attended = vec![0.0_f32; queries.len()];
    for query_head in 0..shape.query_head_count {
        let key_value_head = query_head / queries_per_group;
        let head_span = HeadSpan {
            head_dimension: shape.head_dimension,
            query_token_count,
            key_token_count,
        };
        let head_keys = head_slice(keys, key_value_head, shape.head_dimension, key_token_count);
        let head_values = head_slice(
            values,
            key_value_head,
            shape.head_dimension,
            key_token_count,
        );
        let head_queries = head_slice(queries, query_head, shape.head_dimension, query_token_count);
        let weights = causal_attention_weights(head_queries, head_keys, head_span);
        let head_start = query_head * shape.head_dimension * query_token_count;
        let head_attended =
            &mut attended[head_start..head_start + shape.head_dimension * query_token_count];
        weighted_values(&weights, head_values, head_span, head_attended);
    }
    Ok(attended)
}

/// One head's sizes in a causal attention.
#[derive(Clone, Copy)]
struct HeadSpan {
    head_dimension: usize,
    query_token_count: usize,
    key_token_count: usize,
}

fn head_slice(
    channel_major: &[f32],
    head_index: usize,
    head_dimension: usize,
    token_count: usize,
) -> &[f32] {
    let head_values = head_dimension * token_count;
    &channel_major[head_index * head_values..(head_index + 1) * head_values]
}

/// `[query tokens][key tokens]` attention weights of one head in f64, zero
/// past each query's own token.
fn causal_attention_weights(head_queries: &[f32], head_keys: &[f32], span: HeadSpan) -> Vec<f64> {
    let HeadSpan {
        head_dimension,
        query_token_count,
        key_token_count,
    } = span;
    let score_scale = 1.0 / (head_dimension as f64).sqrt();
    let earlier_token_count = key_token_count - query_token_count;
    let mut weights = vec![0.0_f64; query_token_count * key_token_count];
    for dimension in 0..head_dimension {
        let dimension_queries = &head_queries[dimension * query_token_count..][..query_token_count];
        let dimension_keys = &head_keys[dimension * key_token_count..][..key_token_count];
        for (query_token, query_value) in dimension_queries.iter().enumerate() {
            let visible_key_count = earlier_token_count + query_token + 1;
            let query_row = &mut weights[query_token * key_token_count..][..visible_key_count];
            for (score, key_value) in query_row.iter_mut().zip(dimension_keys) {
                *score += f64::from(*query_value) * f64::from(*key_value);
            }
        }
    }
    for query_token in 0..query_token_count {
        let visible_key_count = earlier_token_count + query_token + 1;
        let query_row = &mut weights[query_token * key_token_count..][..visible_key_count];
        let mut largest_score = f64::NEG_INFINITY;
        for score in query_row.iter() {
            largest_score = largest_score.max(*score * score_scale);
        }
        let mut weight_sum = 0.0_f64;
        for score in query_row.iter_mut() {
            *score = (*score * score_scale - largest_score).exp();
            weight_sum += *score;
        }
        for weight in query_row.iter_mut() {
            *weight /= weight_sum;
        }
    }
    weights
}

/// `head_attended[d][t] = Σ_s weights[t][s] · head_values[d][s]`.
fn weighted_values(
    weights: &[f64],
    head_values: &[f32],
    span: HeadSpan,
    head_attended: &mut [f32],
) {
    for dimension in 0..span.head_dimension {
        let dimension_values =
            &head_values[dimension * span.key_token_count..][..span.key_token_count];
        for query_token in 0..span.query_token_count {
            let query_weights =
                &weights[query_token * span.key_token_count..][..span.key_token_count];
            let mut attended_value = 0.0_f64;
            for (weight, value) in query_weights.iter().zip(dimension_values) {
                attended_value += weight * f64::from(*value);
            }
            head_attended[dimension * span.query_token_count + query_token] = attended_value as f32;
        }
    }
}

/// `a · σ(g)`: the attended values through the output gate.
#[must_use]
pub fn gated_attention(attended: &[f32], output_gate: &[f32]) -> Vec<f32> {
    let mut gated = Vec::with_capacity(attended.len());
    for (attended_value, gate_value) in attended.iter().zip(output_gate) {
        gated.push(attended_value / (1.0 + (-gate_value).exp()));
    }
    gated
}

/// `Wo R_a (a · σ(g))`.
pub fn attention_mixer_output(
    attended: &[f32],
    output_gate: &[f32],
    weights: &AttentionLayerReferenceWeights<'_>,
    shape: AttentionLayerReferenceShape,
) -> Result<Vec<f32>, AttentionLayerReferenceError> {
    let gated = gated_attention(attended, output_gate);
    let rotated = hadamard_rotated(
        &gated,
        weights.attended_signs,
        shape.rotation_block_size,
        shape.token_count,
    );
    Ok(project(
        weights.output_projection,
        &rotated,
        shape.hidden_channels,
        shape.helper_shape(shape.query_head_count),
    )?)
}

fn expect_values(
    tensor_name: &'static str,
    tensor_values: &[f32],
    expected: usize,
) -> Result<(), AttentionLayerReferenceError> {
    if tensor_values.len() == expected {
        Ok(())
    } else {
        Err(AttentionLayerReferenceError::TensorLength {
            tensor_name,
            expected,
            actual: tensor_values.len(),
        })
    }
}

#[cfg(test)]
#[path = "attention_layer_reference_tests.rs"]
mod tests;
