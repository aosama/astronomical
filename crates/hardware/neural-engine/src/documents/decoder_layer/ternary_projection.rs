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
use crate::weights::shared_lookup_tables::{LookupTableBits, SharedLookupTables};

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
///
/// Sub-4-bit lookup tables (`Bits2`, `Bits3`) route through `1x1` convolution
/// (`[outputs, inputs, 1, 1]`) because CoreML8 keeps sub-byte `uint2`/`uint3`
/// `constexpr_lut_to_dense` 100% on the Apple Neural Engine (`off_ane = 0`) on
/// 4D convolution kernels without needing input/output reshape pairs (#3480, #3543).
///
/// Hardware performance note (Apple M5 Pro ANE, 67.1M-weight DRAM-streaming probe):
/// `zin_ane_compiler` expands `constexpr_lut_to_dense` (`Bits8`, `Bits4`, `Bits3`,
/// `Bits2`, whether lowered via `matmul` or `1x1` convolution) to dense FP16 `.hwx`
/// banks streaming at ~`211 GB/s` (`0.585–0.618 ms` at `W = 1` and `0.586–0.594 ms`
/// at `W = 8`). Consequently, lossless `Bits8` maximizes DFlash2 draft acceptance
/// at zero runtime DRAM-bandwidth penalty, and `W = 8` speculative verification
/// executes in virtually identical wall-clock time to `W = 1` single-token decode.
fn part_projection(
    graph: &mut MilGraph,
    x: &GraphValue,
    part_tables: &SharedLookupTables,
    first_input_channel: usize,
) -> Result<GraphValue, DecoderLayerError> {
    let raw_inputs = graph.slice_axis(
        x,
        CHANNEL_AXIS,
        first_input_channel,
        part_tables.input_channels,
    )?;
    let part_inputs = apply_optional_channel_scales(
        graph,
        &raw_inputs,
        "factored_input_scales",
        part_tables.input_channels,
        part_tables
            .factored_scales
            .as_ref()
            .map(|scales| scales.input_scales_fp16.as_slice()),
    )?;
    let use_conv = graph.uses_convolution_projections()
        || matches!(
            part_tables.code_bits,
            LookupTableBits::Bits2 | LookupTableBits::Bits3
        );
    let raw_output = if use_conv {
        let part_weight = graph.lookup_table_weight(part_tables)?;
        graph.convolution(&part_inputs, &part_weight, [0, 0, 0, 0], 1)?
    } else {
        let part_weight = graph.lookup_table_matrix(part_tables)?;
        channel_major_matmul(graph, &part_weight, &part_inputs)?
    };
    apply_optional_channel_scales(
        graph,
        &raw_output,
        "factored_row_scales",
        part_tables.output_channels,
        part_tables
            .factored_scales
            .as_ref()
            .map(|scales| scales.row_scales_fp16.as_slice()),
    )
}

fn apply_optional_channel_scales(
    graph: &mut MilGraph,
    activations: &GraphValue,
    scale_label: &'static str,
    expected_channels: usize,
    scales_fp16: Option<&[u16]>,
) -> Result<GraphValue, DecoderLayerError> {
    let Some(scale_values) = scales_fp16 else {
        return Ok(activations.clone());
    };
    if scale_values.len() != expected_channels {
        return Err(DecoderLayerError::WeightLength {
            weight_name: scale_label,
            actual: scale_values.len(),
            expected: expected_channels,
        });
    }
    let scale_tensor = graph.fp16_constant(&[1, expected_channels, 1, 1], scale_values)?;
    Ok(graph.binary(BinaryOperation::Multiply, activations, &scale_tensor)?)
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
