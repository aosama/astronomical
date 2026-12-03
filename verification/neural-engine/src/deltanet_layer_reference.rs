//! One Gated DeltaNet decoder layer of a Prism ternary checkpoint in exact
//! fp32, stage by stage, from an empty state (issue #2900).
//!
//! It is the yardstick between two engines: comparing the GPU's layer output
//! with it checks that the layer's arithmetic is understood, and comparing a
//! Neural Engine program's stages with it finds where an fp16 program drifts.
//! Every tensor is channel-major `[channels][tokens]`, as the programs read.

use neural_engine::program_shape::{ProgramShape, ProgramShapeError};
use thiserror::Error;

use crate::accelerate_reference::{ReferenceProjectionError, reference_projection};
use crate::gated_delta_reference::{
    GatedDeltaInputs, GatedDeltaReferenceError, GatedDeltaShape, gated_delta_reference,
};

/// The layer's sizes and the tokens one run reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaNetLayerReferenceShape {
    pub hidden_channels: usize,
    pub intermediate_channels: usize,
    pub head_count: usize,
    /// Keys and values share one head dimension in every Qwen 3.5 DeltaNet.
    pub head_dimension: usize,
    pub convolution_kernel_width: usize,
    pub rotation_block_size: usize,
    pub rms_norm_epsilon: f32,
    pub token_count: usize,
}

impl DeltaNetLayerReferenceShape {
    fn head_channels(&self) -> usize {
        self.head_count * self.head_dimension
    }

    fn recurrence_shape(&self) -> GatedDeltaShape {
        GatedDeltaShape {
            head_count: self.head_count,
            key_dimension: self.head_dimension,
            value_dimension: self.head_dimension,
            token_count: self.token_count,
        }
    }
}

/// Every weight, each projection dense and row-major `[outputs][inputs]` in
/// the rotated basis the checkpoint stores it in.
#[derive(Clone, Copy, Debug)]
pub struct DeltaNetLayerReferenceWeights<'weights> {
    pub input_norm_gain: &'weights [f32],
    pub post_mixer_norm_gain: &'weights [f32],
    /// Queries', keys', values' rows, then the output gate's.
    pub query_key_value_and_gate: &'weights [f32],
    /// `[convolution channels][kernel width]`.
    pub convolution_weight: &'weights [f32],
    /// The gates' weights, read from the unrotated normalized stream.
    pub update_logit_weight: &'weights [f32],
    pub decay_input_weight: &'weights [f32],
    /// `A_log` and `dt_bias`, one a head.
    pub decay_rate_logarithm: &'weights [f32],
    pub decay_interval_bias: &'weights [f32],
    pub output_projection: &'weights [f32],
    pub head_norm_gain: &'weights [f32],
    /// The gate's rows, then the up projection's.
    pub gate_and_up: &'weights [f32],
    pub down: &'weights [f32],
    pub hidden_signs: &'weights [f32],
    pub value_signs: &'weights [f32],
    pub intermediate_signs: &'weights [f32],
}

/// What each stage of the layer produced.
pub struct DeltaNetLayerStages {
    /// `rms_norm(x) · gain`, the mixer's input.
    pub normalized: Vec<f32>,
    /// What the recurrence read: normalized queries and keys, values,
    /// log-decays and update rates, each channel-major.
    pub recurrence_inputs: RecurrenceInputValues,
    /// The recurrence's outputs, before the gated norm.
    pub recurrence_outputs: Vec<f32>,
    /// The output gate's pre-activations `z`.
    pub output_gate: Vec<f32>,
    /// The mixer's contribution to the residual stream.
    pub mixed: Vec<f32>,
    /// `x + mixed`.
    pub mixer_residual: Vec<f32>,
    /// The layer's output.
    pub layer_outputs: Vec<f32>,
}

/// The recurrence's inputs, owned.
pub struct RecurrenceInputValues {
    pub queries: Vec<f32>,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub log_decays: Vec<f32>,
    pub update_rates: Vec<f32>,
}

#[derive(Debug, Error)]
pub enum DeltaNetLayerReferenceError {
    #[error(transparent)]
    Shape(#[from] ProgramShapeError),
    #[error(transparent)]
    Projection(#[from] ReferenceProjectionError),
    #[error(transparent)]
    Recurrence(#[from] GatedDeltaReferenceError),
    #[error("the hidden states hold {actual} values where the shape needs {expected}")]
    HiddenStatesLength { expected: usize, actual: usize },
}

/// Runs the layer over channel-major `hidden_states` from an empty state.
pub fn deltanet_layer_reference(
    shape: DeltaNetLayerReferenceShape,
    weights: &DeltaNetLayerReferenceWeights<'_>,
    hidden_states: &[f32],
) -> Result<DeltaNetLayerStages, DeltaNetLayerReferenceError> {
    let expected = shape.hidden_channels * shape.token_count;
    if hidden_states.len() != expected {
        return Err(DeltaNetLayerReferenceError::HiddenStatesLength {
            expected,
            actual: hidden_states.len(),
        });
    }
    let normalized = channel_rms_norm(hidden_states, weights.input_norm_gain, shape);
    let (recurrence_inputs, output_gate) = recurrence_inputs(&normalized, weights, shape)?;
    let recurrence_outputs = recurrence_from_empty_state(&recurrence_inputs, shape)?;
    let mixed = mixer_output(&recurrence_outputs, &output_gate, weights, shape)?;
    let mixer_residual = elementwise_sum(hidden_states, &mixed);
    let layer_outputs = mlp_residual(&mixer_residual, &weights.mlp(), shape)?;
    Ok(DeltaNetLayerStages {
        normalized,
        recurrence_inputs,
        recurrence_outputs,
        output_gate,
        mixed,
        mixer_residual,
        layer_outputs,
    })
}

/// Projections, convolution, head norms and gates: what the recurrence reads.
/// Also returns the output gate's pre-activations.
fn recurrence_inputs(
    normalized: &[f32],
    weights: &DeltaNetLayerReferenceWeights<'_>,
    shape: DeltaNetLayerReferenceShape,
) -> Result<(RecurrenceInputValues, Vec<f32>), DeltaNetLayerReferenceError> {
    let head_channels = shape.head_channels();
    let token_count = shape.token_count;
    let rotated = hadamard_rotated(
        normalized,
        weights.hidden_signs,
        shape.rotation_block_size,
        token_count,
    );
    let projected = project(
        weights.query_key_value_and_gate,
        &rotated,
        4 * head_channels,
        shape,
    )?;
    let (mixed_inputs, output_gate) = projected.split_at(3 * head_channels * token_count);
    let convolved = causal_silu_convolution(mixed_inputs, weights.convolution_weight, shape);
    let (queries, keys_and_values) = convolved.split_at(head_channels * token_count);
    let (keys, values) = keys_and_values.split_at(head_channels * token_count);
    let head_dimension = shape.head_dimension as f32;
    let update_logits = project(
        weights.update_logit_weight,
        normalized,
        shape.head_count,
        shape,
    )?;
    let decay_inputs = project(
        weights.decay_input_weight,
        normalized,
        shape.head_count,
        shape,
    )?;
    let (update_rates, log_decays) = gates(&update_logits, &decay_inputs, weights, shape);
    let inputs = RecurrenceInputValues {
        queries: per_head_l2_normalized(queries, 1.0 / head_dimension.sqrt(), shape),
        keys: per_head_l2_normalized(keys, 1.0, shape),
        values: values.to_vec(),
        log_decays,
        update_rates,
    };
    Ok((inputs, output_gate.to_vec()))
}

/// The exact recurrence over `inputs` from a zero state.
pub fn recurrence_from_empty_state(
    inputs: &RecurrenceInputValues,
    shape: DeltaNetLayerReferenceShape,
) -> Result<Vec<f32>, DeltaNetLayerReferenceError> {
    let initial_state = vec![0.0; shape.recurrence_shape().state_element_count()];
    let recurrence = gated_delta_reference(
        shape.recurrence_shape(),
        &GatedDeltaInputs {
            queries: &inputs.queries,
            keys: &inputs.keys,
            values: &inputs.values,
            log_decays: &inputs.log_decays,
            update_rates: &inputs.update_rates,
            initial_state: &initial_state,
        },
    )?;
    Ok(recurrence.outputs)
}

/// `Wo R_v (rms_norm_head(o) · gain · silu(z))`.
pub fn mixer_output(
    recurrence_outputs: &[f32],
    output_gate: &[f32],
    weights: &DeltaNetLayerReferenceWeights<'_>,
    shape: DeltaNetLayerReferenceShape,
) -> Result<Vec<f32>, DeltaNetLayerReferenceError> {
    let token_count = shape.token_count;
    let mut gated = per_head_rms_norm(recurrence_outputs, weights.head_norm_gain, shape);
    for (gated_value, gate_value) in gated.iter_mut().zip(output_gate) {
        *gated_value *= silu(*gate_value);
    }
    let rotated = hadamard_rotated(
        &gated,
        weights.value_signs,
        shape.rotation_block_size,
        token_count,
    );
    project(
        weights.output_projection,
        &rotated,
        shape.hidden_channels,
        shape,
    )
}

/// The MLP's weights, which a DeltaNet layer and a full-attention layer
/// hold alike.
#[derive(Clone, Copy, Debug)]
pub struct MlpReferenceWeights<'weights> {
    pub post_mixer_norm_gain: &'weights [f32],
    /// `[2·intermediate][hidden]`: the gate's rows, then the up projection's.
    pub gate_and_up: &'weights [f32],
    pub down: &'weights [f32],
    pub hidden_signs: &'weights [f32],
    pub intermediate_signs: &'weights [f32],
}

impl<'weights> DeltaNetLayerReferenceWeights<'weights> {
    #[must_use]
    pub fn mlp(&self) -> MlpReferenceWeights<'weights> {
        MlpReferenceWeights {
            post_mixer_norm_gain: self.post_mixer_norm_gain,
            gate_and_up: self.gate_and_up,
            down: self.down,
            hidden_signs: self.hidden_signs,
            intermediate_signs: self.intermediate_signs,
        }
    }
}

/// `r + down(R₆(silu(gate) · up))` of `rms_norm(r)`. Of `shape` it reads the
/// hidden and intermediate channels, the rotation block, ε and the tokens.
pub fn mlp_residual(
    mixer_residual: &[f32],
    weights: &MlpReferenceWeights<'_>,
    shape: DeltaNetLayerReferenceShape,
) -> Result<Vec<f32>, DeltaNetLayerReferenceError> {
    let token_count = shape.token_count;
    let intermediate = shape.intermediate_channels;
    let normalized = channel_rms_norm(mixer_residual, weights.post_mixer_norm_gain, shape);
    let rotated = hadamard_rotated(
        &normalized,
        weights.hidden_signs,
        shape.rotation_block_size,
        token_count,
    );
    let gate_and_up = project(weights.gate_and_up, &rotated, 2 * intermediate, shape)?;
    let (gate, up) = gate_and_up.split_at(intermediate * token_count);
    let mut gated = Vec::with_capacity(up.len());
    for (gate_value, up_value) in gate.iter().zip(up) {
        gated.push(silu(*gate_value) * up_value);
    }
    let rotated_gated = hadamard_rotated(
        &gated,
        weights.intermediate_signs,
        shape.rotation_block_size,
        token_count,
    );
    let projected = project(weights.down, &rotated_gated, shape.hidden_channels, shape)?;
    Ok(elementwise_sum(mixer_residual, &projected))
}

/// `β = σ(b)` and `log g = −exp(A_log) · softplus(a + dt_bias)`, `[heads][tokens]`.
pub fn gates(
    update_logits: &[f32],
    decay_inputs: &[f32],
    weights: &DeltaNetLayerReferenceWeights<'_>,
    shape: DeltaNetLayerReferenceShape,
) -> (Vec<f32>, Vec<f32>) {
    let mut update_rates = Vec::with_capacity(update_logits.len());
    for update_logit in update_logits {
        update_rates.push(1.0 / (1.0 + (-update_logit).exp()));
    }
    let mut log_decays = Vec::with_capacity(decay_inputs.len());
    for (gate_index, decay_input) in decay_inputs.iter().enumerate() {
        let head_index = gate_index / shape.token_count;
        let biased = decay_input + weights.decay_interval_bias[head_index];
        let softplus = if biased > 20.0 {
            biased
        } else {
            biased.exp().ln_1p()
        };
        log_decays.push(-weights.decay_rate_logarithm[head_index].exp() * softplus);
    }
    (update_rates, log_decays)
}

pub fn project(
    row_major_weight: &[f32],
    channel_major: &[f32],
    output_channels: usize,
    shape: DeltaNetLayerReferenceShape,
) -> Result<Vec<f32>, DeltaNetLayerReferenceError> {
    let input_channels = channel_major.len() / shape.token_count;
    let projection_shape = ProgramShape::new(input_channels, output_channels, shape.token_count)?;
    Ok(reference_projection(
        projection_shape,
        row_major_weight,
        channel_major,
    )?)
}

/// Per token, `x / √(mean over channels of x² + ε) · gain`.
pub fn channel_rms_norm(
    channel_major: &[f32],
    gain: &[f32],
    shape: DeltaNetLayerReferenceShape,
) -> Vec<f32> {
    let token_count = shape.token_count;
    let channel_count = gain.len();
    let mut normalized = channel_major.to_vec();
    for token_index in 0..token_count {
        let mut square_sum = 0.0_f64;
        for channel_index in 0..channel_count {
            let element = f64::from(channel_major[channel_index * token_count + token_index]);
            square_sum += element * element;
        }
        let inverse_rms =
            1.0 / (square_sum / channel_count as f64 + f64::from(shape.rms_norm_epsilon)).sqrt();
        for (channel_index, channel_gain) in gain.iter().enumerate() {
            normalized[channel_index * token_count + token_index] *=
                inverse_rms as f32 * channel_gain;
        }
    }
    normalized
}

/// Per head and token, the head's `head_dimension` channels over their RMS,
/// times `gain` per dimension.
pub fn per_head_rms_norm(
    channel_major: &[f32],
    gain: &[f32],
    shape: DeltaNetLayerReferenceShape,
) -> Vec<f32> {
    let head_values = shape.head_dimension * shape.token_count;
    let head_shape = DeltaNetLayerReferenceShape {
        hidden_channels: shape.head_dimension,
        ..shape
    };
    let mut normalized = Vec::with_capacity(channel_major.len());
    for head_block in channel_major.chunks_exact(head_values) {
        normalized.extend(channel_rms_norm(head_block, gain, head_shape));
    }
    normalized
}

/// Per head and token, `scale · x / ‖x‖`, written as the layer's scaled RMS
/// norm with the same ε: `rms_norm(x) = √D · x / ‖x‖`, so the gain is `scale / √D`.
pub fn per_head_l2_normalized(
    channel_major: &[f32],
    scale: f32,
    shape: DeltaNetLayerReferenceShape,
) -> Vec<f32> {
    let unit_gain = vec![scale / (shape.head_dimension as f32).sqrt(); shape.head_dimension];
    per_head_rms_norm(channel_major, &unit_gain, shape)
}

/// The causal depthwise convolution from zeros, then SiLU.
pub fn causal_silu_convolution(
    channel_major: &[f32],
    convolution_weight: &[f32],
    shape: DeltaNetLayerReferenceShape,
) -> Vec<f32> {
    let mut activated = causal_convolution(channel_major, convolution_weight, shape);
    for convolved_value in &mut activated {
        *convolved_value = silu(*convolved_value);
    }
    activated
}

/// The causal depthwise convolution from zeros: each channel's own
/// `kernel_width` taps over its last `kernel_width` tokens.
pub fn causal_convolution(
    channel_major: &[f32],
    convolution_weight: &[f32],
    shape: DeltaNetLayerReferenceShape,
) -> Vec<f32> {
    let token_count = shape.token_count;
    let kernel_width = shape.convolution_kernel_width;
    let mut convolved = Vec::with_capacity(channel_major.len());
    for (channel_row, channel_taps) in channel_major
        .chunks_exact(token_count)
        .zip(convolution_weight.chunks_exact(kernel_width))
    {
        for token_index in 0..token_count {
            let mut sum = 0.0_f32;
            for (tap_index, tap) in channel_taps.iter().enumerate() {
                // Tap `kernel_width − 1` reads this token, tap 0 the oldest.
                let offset = kernel_width - 1 - tap_index;
                if token_index >= offset {
                    sum += tap * channel_row[token_index - offset];
                }
            }
            convolved.push(sum);
        }
    }
    convolved
}

/// `H_blocks · (signs ⊙ x)` per token, by the fast Walsh-Hadamard transform.
pub fn hadamard_rotated(
    channel_major: &[f32],
    signs: &[f32],
    block_size: usize,
    token_count: usize,
) -> Vec<f32> {
    let mut rotated = vec![0.0_f32; channel_major.len()];
    let normalizer = 1.0 / (block_size as f32).sqrt();
    let mut block_values = vec![0.0_f32; block_size];
    for token_index in 0..token_count {
        for (block_index, block_signs) in signs.chunks_exact(block_size).enumerate() {
            for (offset, sign) in block_signs.iter().enumerate() {
                let channel_index = block_index * block_size + offset;
                block_values[offset] =
                    channel_major[channel_index * token_count + token_index] * sign;
            }
            walsh_hadamard_in_place(&mut block_values);
            for (offset, transformed) in block_values.iter().enumerate() {
                let channel_index = block_index * block_size + offset;
                rotated[channel_index * token_count + token_index] = transformed * normalizer;
            }
        }
    }
    rotated
}

/// The unnormalized Sylvester-ordered transform: entry `(r, c)` is
/// `(−1)^popcount(r & c)`.
fn walsh_hadamard_in_place(block_values: &mut [f32]) {
    let mut half_width = 1;
    while half_width < block_values.len() {
        for pair_start in (0..block_values.len()).step_by(2 * half_width) {
            for offset in pair_start..pair_start + half_width {
                let (left, right) = (block_values[offset], block_values[offset + half_width]);
                block_values[offset] = left + right;
                block_values[offset + half_width] = left - right;
            }
        }
        half_width *= 2;
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn elementwise_sum(left: &[f32], right: &[f32]) -> Vec<f32> {
    let mut summed = Vec::with_capacity(left.len());
    for (left_value, right_value) in left.iter().zip(right) {
        summed.push(left_value + right_value);
    }
    summed
}

#[cfg(test)]
#[path = "deltanet_layer_reference_tests.rs"]
mod tests;
