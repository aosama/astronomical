//! The layer's second half: `r + down(R₆(silu(gate(R₂ m)) · up(R₂ m)))` with
//! `m = rms_norm(r)`, where `R₂` and `R₆` are the Prism rotations over the
//! hidden and intermediate widths.
//!
//! The gate and up projections read the same rotated input, so they are one
//! matmul whose rows are the gate's then the up projection's: one weight
//! read and one launch instead of two. The down projection reads small
//! values, so it goes through the input gain `ternary_projection` describes.

use super::accurate_activations::accurate_silu;
use super::hadamard_rotation::hadamard_rotated;
use super::layer_error::DecoderLayerError;
use super::layer_shape::DecoderLayerShape;
use super::root_mean_square_norm::weighted_root_mean_square_norm;
use super::ternary_projection::{amplified_lookup_table_projection, lookup_table_projection};
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::weights::shared_lookup_tables::SharedLookupTables;

const CHANNEL_AXIS: usize = 1;

/// One layer's MLP weights, the projections already in lookup-table form.
#[derive(Clone, Copy, Debug)]
pub struct DecoderMlpWeights<'weights> {
    pub post_mixer_norm_gain: &'weights [f32],
    /// `[2 · intermediate][hidden]` contraction parts: the gate's rows, then up's.
    pub gate_and_up: &'weights [SharedLookupTables],
    /// `[hidden][intermediate]` contraction parts.
    pub down: &'weights [SharedLookupTables],
    pub hidden_signs: &'weights [f32],
    pub intermediate_signs: &'weights [f32],
}

/// `mixer_residual` plus the MLP of its normalization.
pub(crate) fn decoder_mlp_residual(
    graph: &mut MilGraph,
    mixer_residual: &GraphValue,
    weights: &DecoderMlpWeights<'_>,
    shape: DecoderLayerShape,
) -> Result<GraphValue, DecoderLayerError> {
    let residual_scale = graph.residual_stream_scale();
    let effective_epsilon = residual_scale.effective_rms_norm_epsilon(shape.rms_norm_epsilon);
    let normalized = weighted_root_mean_square_norm(
        graph,
        mixer_residual,
        CHANNEL_AXIS,
        weights.post_mixer_norm_gain,
        effective_epsilon,
    )?;
    let rotated = hadamard_rotated(
        graph,
        &normalized,
        weights.hidden_signs,
        shape.rotation_block_size,
    )?;
    let intermediate = shape.intermediate_channels;
    let gate_and_up = lookup_table_projection(
        graph,
        &rotated,
        "gate and up",
        weights.gate_and_up,
        2 * intermediate,
    )?;
    let gated = gated_intermediate(graph, &gate_and_up, intermediate)?;
    let rotated_gated = hadamard_rotated(
        graph,
        &gated,
        weights.intermediate_signs,
        shape.rotation_block_size,
    )?;
    let projected = amplified_lookup_table_projection(
        graph,
        &rotated_gated,
        "down",
        weights.down,
        shape.hidden_channels,
    )?;
    Ok(residual_scale.add_scaled_contribution(graph, mixer_residual, &projected)?)
}

/// `silu(gate) · up` from the stacked `[gate rows, up rows]` projection.
pub fn gated_intermediate(
    graph: &mut MilGraph,
    gate_and_up: &GraphValue,
    intermediate_channels: usize,
) -> Result<GraphValue, DecoderLayerError> {
    let gate = graph.slice_axis(gate_and_up, CHANNEL_AXIS, 0, intermediate_channels)?;
    let up = graph.slice_axis(
        gate_and_up,
        CHANNEL_AXIS,
        intermediate_channels,
        intermediate_channels,
    )?;
    let activated_gate = accurate_silu(graph, &gate)?;
    Ok(graph.binary(BinaryOperation::Multiply, &activated_gate, &up)?)
}

#[cfg(test)]
#[path = "decoder_mlp_tests.rs"]
mod tests;
