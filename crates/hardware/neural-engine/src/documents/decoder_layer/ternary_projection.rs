//! The layer's projections as matmuls over `[1, channels, 1, width]` values.
//!
//! A ternary projection is stored as 8-bit codes into lookup tables that
//! several rows share, the form `shared_lookup_tables` describes. One table
//! holds at most 256 values, and a 2-bit Bonsai row holds about two values per
//! 128-input block plus zero, so a wide input is split into contraction parts:
//! each part is its own matmul over its slice of the inputs, and the
//! parts' outputs add up. A part of 2,048 inputs lets 8 rows share a table
//! with nothing rounded on Bonsai 2B.

use super::layer_error::{DecoderLayerError, expect_length};
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::weights::half_precision::f32_slice_to_f16_bits;
use crate::weights::shared_lookup_tables::SharedLookupTables;

const CHANNEL_AXIS: usize = 1;

/// `W x` with `W` given as contraction parts in input order, each one
/// `[output_channels][part inputs]`.
pub fn lookup_table_projection(
    graph: &mut MilGraph,
    x: &GraphValue,
    weight_name: &'static str,
    contraction_parts: &[SharedLookupTables],
    output_channels: usize,
) -> Result<GraphValue, DecoderLayerError> {
    check_contraction_parts(weight_name, contraction_parts, x, output_channels)?;
    // `check_contraction_parts` refused an empty list, so the first part exists.
    let mut projected_sum = part_projection(graph, x, &contraction_parts[0], 0)?;
    let mut first_input_channel = contraction_parts[0].input_channels;
    for part_tables in &contraction_parts[1..] {
        let part_output = part_projection(graph, x, part_tables, first_input_channel)?;
        projected_sum = graph.binary(BinaryOperation::Add, &projected_sum, &part_output)?;
        first_input_channel += part_tables.input_channels;
    }
    Ok(projected_sum)
}

/// A gain for a projection whose inputs are small. The Neural Engine drops
/// any product below fp16's smallest normal value, `6.1e-5`: with ternary
/// weights near `0.015` that is every input under `4e-3`. Bonsai 2B's output
/// and down projections read inputs of rms `0.066` and `0.045`, and came out
/// `0.3 %` and `0.8 %` off; read through this gain they are `0.02 %` and
/// `0.04 %` off (issue #2900, rung 3). A power of two, so scaling by it and
/// back rounds nothing.
pub const SMALL_INPUT_GAIN: f32 = 64.0;

/// `W x` computed as `W (gain · x) / gain`, for inputs too small to multiply
/// as they are.
pub fn amplified_lookup_table_projection(
    graph: &mut MilGraph,
    x: &GraphValue,
    weight_name: &'static str,
    contraction_parts: &[SharedLookupTables],
    output_channels: usize,
) -> Result<GraphValue, DecoderLayerError> {
    let amplified = graph.scale(x, SMALL_INPUT_GAIN)?;
    let amplified_projection = lookup_table_projection(
        graph,
        &amplified,
        weight_name,
        contraction_parts,
        output_channels,
    )?;
    Ok(graph.scale(&amplified_projection, 1.0 / SMALL_INPUT_GAIN)?)
}

/// One contraction part's matmul (or 1x1 convolution) over its slice of the inputs.
fn part_projection(
    graph: &mut MilGraph,
    x: &GraphValue,
    part_tables: &SharedLookupTables,
    first_input_channel: usize,
) -> Result<GraphValue, DecoderLayerError> {
    let part_inputs = graph.slice_axis(
        x,
        CHANNEL_AXIS,
        first_input_channel,
        part_tables.input_channels,
    )?;
    if graph.uses_convolution_projections() {
        let part_weight = graph.lookup_table_weight(part_tables)?;
        return Ok(graph.convolution(&part_inputs, &part_weight, [0, 0, 0, 0], 1)?);
    }
    let part_weight = graph.lookup_table_matrix(part_tables)?;
    channel_major_matmul(graph, &part_weight, &part_inputs)
}

/// `W x` for an `[outputs, inputs]` weight over `[1, inputs, 1, tokens]`, as a
/// matmul, whose weight the Neural Engine takes straight from a lookup table
/// as an `[outputs, inputs]` matrix (it refuses a reshaped one). Measured
/// alone on Bonsai 2B's real values it is exact to fp16 rounding, about
/// `2.4e-4` (issue #2900, rung 3).
fn channel_major_matmul(
    graph: &mut MilGraph,
    weight: &GraphValue,
    x: &GraphValue,
) -> Result<GraphValue, DecoderLayerError> {
    let output_channels = weight.dimensions()[0];
    let input_channels = x.dimensions()[CHANNEL_AXIS];
    let token_count = x.dimensions()[3];
    let input_matrix = graph.reshape(x, &[input_channels, token_count])?;
    let projected = graph.matmul(weight, &input_matrix, false, false)?;
    Ok(graph.reshape(&projected, &[1, output_channels, 1, token_count])?)
}

/// `W x` for a small dense fp32 weight, row-major `[output_channels][inputs]`.
pub fn dense_projection(
    graph: &mut MilGraph,
    x: &GraphValue,
    weight_name: &'static str,
    row_major_weight: &[f32],
    output_channels: usize,
) -> Result<GraphValue, DecoderLayerError> {
    let input_channels = x.dimensions()[CHANNEL_AXIS];
    expect_length(
        weight_name,
        row_major_weight,
        output_channels * input_channels,
    )?;
    let weight = graph.fp16_constant(
        &[output_channels, input_channels],
        &f32_slice_to_f16_bits(row_major_weight),
    )?;
    channel_major_matmul(graph, &weight, x)
}

/// The parts must cover every input once and all produce `output_channels`.
fn check_contraction_parts(
    weight_name: &'static str,
    contraction_parts: &[SharedLookupTables],
    x: &GraphValue,
    output_channels: usize,
) -> Result<(), DecoderLayerError> {
    let expected_inputs = x.dimensions()[CHANNEL_AXIS];
    let mut covered_inputs = 0;
    let mut part_output_channels = Vec::with_capacity(contraction_parts.len());
    for part_tables in contraction_parts {
        covered_inputs += part_tables.input_channels;
        part_output_channels.push(part_tables.output_channels);
    }
    let mut every_part_fits = true;
    for part_outputs in &part_output_channels {
        every_part_fits &= *part_outputs == output_channels;
    }
    if contraction_parts.is_empty() || covered_inputs != expected_inputs || !every_part_fits {
        return Err(DecoderLayerError::ProjectionPartsMismatch {
            weight_name,
            covered_inputs,
            output_channels: part_output_channels,
            expected_inputs,
            expected_outputs: output_channels,
        });
    }
    Ok(())
}

#[cfg(test)]
#[path = "ternary_projection_tests.rs"]
mod tests;
