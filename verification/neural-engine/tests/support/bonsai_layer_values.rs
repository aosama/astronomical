//! Every value between two primitives of one Bonsai 2B DeltaNet layer, exact
//! in fp32 over real hidden states (issue #2900, rung 3): what each primitive
//! is handed when it is measured alone, so no primitive's error reaches the
//! next one's measurement.

use astronomical_neural_engine_research::deltanet_layer_reference::{
    DeltaNetLayerReferenceError, DeltaNetLayerReferenceShape, DeltaNetLayerReferenceWeights,
    RecurrenceInputValues, causal_silu_convolution, channel_rms_norm, gates, hadamard_rotated,
    per_head_l2_normalized, per_head_rms_norm, project, recurrence_from_empty_state, silu,
};
use neural_engine::weights::half_precision::{f16_bits_slice_to_f32, f32_slice_to_f16_bits};

/// The layer's values in the order the layer computes them, channel-major.
pub(crate) struct BonsaiLayerValues {
    pub(crate) hidden_states: Vec<f32>,
    pub(crate) normalized: Vec<f32>,
    pub(crate) rotated: Vec<f32>,
    /// Queries, keys and values before the convolution, then the output gate.
    pub(crate) projected: Vec<f32>,
    /// Queries, keys and values after the convolution and SiLU.
    pub(crate) convolved: Vec<f32>,
    pub(crate) recurrence_inputs: RecurrenceInputValues,
    pub(crate) recurrence_outputs: Vec<f32>,
    pub(crate) gated: Vec<f32>,
    pub(crate) rotated_gated: Vec<f32>,
    pub(crate) mixer_residual: Vec<f32>,
    pub(crate) post_mixer_normalized: Vec<f32>,
    pub(crate) post_mixer_rotated: Vec<f32>,
    pub(crate) gate_and_up: Vec<f32>,
    pub(crate) gated_intermediate: Vec<f32>,
    pub(crate) rotated_intermediate: Vec<f32>,
}

impl BonsaiLayerValues {
    pub(crate) fn exact(
        shape: DeltaNetLayerReferenceShape,
        weights: &DeltaNetLayerReferenceWeights<'_>,
        hidden_states: &[f32],
    ) -> Result<Self, DeltaNetLayerReferenceError> {
        let token_count = shape.token_count;
        let head_channels = shape.head_count * shape.head_dimension;
        let block_size = shape.rotation_block_size;
        let normalized = channel_rms_norm(hidden_states, weights.input_norm_gain, shape);
        let rotated = hadamard_rotated(&normalized, weights.hidden_signs, block_size, token_count);
        let projected = project(
            weights.query_key_value_and_gate,
            &rotated,
            4 * head_channels,
            shape,
        )?;
        let (mixed_inputs, output_gate) = projected.split_at(3 * head_channels * token_count);
        let convolved = causal_silu_convolution(mixed_inputs, weights.convolution_weight, shape);
        let recurrence_inputs = exact_recurrence_inputs(&normalized, &convolved, weights, shape)?;
        let recurrence_outputs = recurrence_from_empty_state(&recurrence_inputs, shape)?;
        let gated = exact_gated_head_norm(&recurrence_outputs, output_gate, weights, shape);
        let rotated_gated = hadamard_rotated(&gated, weights.value_signs, block_size, token_count);
        let mixed = project(
            weights.output_projection,
            &rotated_gated,
            shape.hidden_channels,
            shape,
        )?;
        let mut mixer_residual = hidden_states.to_vec();
        for (residual_value, mixed_value) in mixer_residual.iter_mut().zip(&mixed) {
            *residual_value += mixed_value;
        }
        let post_mixer_normalized =
            channel_rms_norm(&mixer_residual, weights.post_mixer_norm_gain, shape);
        let post_mixer_rotated = hadamard_rotated(
            &post_mixer_normalized,
            weights.hidden_signs,
            block_size,
            token_count,
        );
        let gate_and_up = project(
            weights.gate_and_up,
            &post_mixer_rotated,
            2 * shape.intermediate_channels,
            shape,
        )?;
        let gated_intermediate = exact_gated_intermediate(&gate_and_up);
        let rotated_intermediate = hadamard_rotated(
            &gated_intermediate,
            weights.intermediate_signs,
            block_size,
            token_count,
        );
        Ok(Self {
            hidden_states: hidden_states.to_vec(),
            normalized,
            rotated,
            projected,
            convolved,
            recurrence_inputs,
            recurrence_outputs,
            gated,
            rotated_gated,
            mixer_residual,
            post_mixer_normalized,
            post_mixer_rotated,
            gate_and_up,
            gated_intermediate,
            rotated_intermediate,
        })
    }
}

/// The head norms of the convolved queries and keys, and the two gates.
pub(crate) fn exact_recurrence_inputs(
    normalized: &[f32],
    convolved: &[f32],
    weights: &DeltaNetLayerReferenceWeights<'_>,
    shape: DeltaNetLayerReferenceShape,
) -> Result<RecurrenceInputValues, DeltaNetLayerReferenceError> {
    let head_values = shape.head_count * shape.head_dimension * shape.token_count;
    let (queries, keys_and_values) = convolved.split_at(head_values);
    let (keys, values) = keys_and_values.split_at(head_values);
    let (update_rates, log_decays) = exact_gates(normalized, weights, shape)?;
    Ok(RecurrenceInputValues {
        queries: per_head_l2_normalized(queries, exact_query_scale(shape), shape),
        keys: per_head_l2_normalized(keys, 1.0, shape),
        values: values.to_vec(),
        log_decays,
        update_rates,
    })
}

/// The model divides a query by `√D` after normalizing it to unit length.
pub(crate) fn exact_query_scale(shape: DeltaNetLayerReferenceShape) -> f32 {
    1.0 / (shape.head_dimension as f32).sqrt()
}

/// `(update rates, log decays)` from the unrotated normalized stream.
pub(crate) fn exact_gates(
    normalized: &[f32],
    weights: &DeltaNetLayerReferenceWeights<'_>,
    shape: DeltaNetLayerReferenceShape,
) -> Result<(Vec<f32>, Vec<f32>), DeltaNetLayerReferenceError> {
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
    Ok(gates(&update_logits, &decay_inputs, weights, shape))
}

/// `rms_norm_head(o) · gain · silu(z)`.
pub(crate) fn exact_gated_head_norm(
    recurrence_outputs: &[f32],
    output_gate: &[f32],
    weights: &DeltaNetLayerReferenceWeights<'_>,
    shape: DeltaNetLayerReferenceShape,
) -> Vec<f32> {
    let mut gated = per_head_rms_norm(recurrence_outputs, weights.head_norm_gain, shape);
    for (gated_value, gate_value) in gated.iter_mut().zip(output_gate) {
        *gated_value *= silu(*gate_value);
    }
    gated
}

/// `silu(gate) · up` from the stacked `[gate rows, up rows]` values.
pub(crate) fn exact_gated_intermediate(gate_and_up: &[f32]) -> Vec<f32> {
    let (gate, up) = gate_and_up.split_at(gate_and_up.len() / 2);
    let mut gated = Vec::with_capacity(up.len());
    for (gate_value, up_value) in gate.iter().zip(up) {
        gated.push(silu(*gate_value) * up_value);
    }
    gated
}

/// The values a program really reads: each one rounded to fp16.
pub(crate) fn fp16_rounded_values(exact_values: &[f32]) -> Vec<f32> {
    f16_bits_slice_to_f32(&f32_slice_to_f16_bits(exact_values))
}
