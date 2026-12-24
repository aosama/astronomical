//! Pure 4D MIL implementation of DFlash2's grouped dynamic causal convolution.
//!
//! Mirrors `engine_core::speculative_decoding::dflash_drafter::grouped_dynamic_convolution`
//! using strictly rank-4 `[1, group_count, group_size, block_size]` tensors so
//! Core ML keeps 100% of operations on the Apple Neural Engine (`off_ane = 0`).

use super::drafter_shape::{DFlashDrafterError, DFlashDrafterShape, DrafterWeightEncoding};
use super::drafter_weights::{DrafterConvWeights, drafter_linear_conv1x1};
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::weights::half_precision::f32_slice_to_f16_bits;

const CHANNEL_AXIS: usize = 1;
const TOKEN_AXIS: usize = 3;

/// Stage-0 output: convolved sublayer input plus the predicted two-stage
/// dynamic kernels kept for the stage-1 sublayer output convolution.
pub(super) struct ConvolvedDrafterSublayerInput {
    pub convolved_rows: GraphValue,
    pub predicted_kernels: GraphValue,
}

/// Predicts both stages' dynamic kernels from `normalized_rows`
/// (`[1, hidden_size, 1, block_size]`) and applies stage 0.
pub(super) fn convolve_drafter_sublayer_input(
    graph: &mut MilGraph,
    normalized_rows: &GraphValue,
    weights: &DrafterConvWeights,
    shape: &DFlashDrafterShape,
    encoding: DrafterWeightEncoding,
) -> Result<ConvolvedDrafterSublayerInput, DFlashDrafterError> {
    let predicted_kernels =
        drafter_linear_conv1x1(graph, normalized_rows, &weights.kernel_projection, encoding)?;
    let convolved_rows = convolve_stage(
        graph,
        normalized_rows,
        &predicted_kernels,
        &weights.base_kernel,
        0,
        shape,
    )?;
    Ok(ConvolvedDrafterSublayerInput {
        convolved_rows,
        predicted_kernels,
    })
}

/// Applies stage 1 of the grouped dynamic causal convolution to `sublayer_output`
/// using the `predicted_kernels` retained from stage 0.
pub(super) fn convolve_drafter_sublayer_output(
    graph: &mut MilGraph,
    sublayer_output: &GraphValue,
    predicted_kernels: &GraphValue,
    weights: &DrafterConvWeights,
    shape: &DFlashDrafterShape,
) -> Result<GraphValue, DFlashDrafterError> {
    convolve_stage(
        graph,
        sublayer_output,
        predicted_kernels,
        &weights.base_kernel,
        1,
        shape,
    )
}

fn convolve_stage(
    graph: &mut MilGraph,
    rows: &GraphValue,
    predicted_kernels: &GraphValue,
    base_kernel: &[f32],
    stage: usize,
    shape: &DFlashDrafterShape,
) -> Result<GraphValue, DFlashDrafterError> {
    let group_count = shape.conv_group_count();
    let group_size = shape.conv_group_size;
    let block_size = shape.block_size;
    let grouped_rows = graph.reshape(rows, &[1, group_count, group_size, block_size])?;

    let mut accumulator: Option<GraphValue> = None;
    for tap in 0..shape.conv_kernel_size {
        let shifted = shifted_rows(
            graph,
            &grouped_rows,
            tap,
            group_count,
            group_size,
            block_size,
        )?;
        let fixed_offset = (stage * shape.conv_kernel_size + tap) * shape.hidden_size;
        let fixed_fp16 =
            f32_slice_to_f16_bits(&base_kernel[fixed_offset..fixed_offset + shape.hidden_size]);
        let fixed_kernel = graph.fp16_constant(&[1, group_count, group_size, 1], &fixed_fp16)?;

        let pred_channel_offset = (stage * shape.conv_kernel_size + tap) * group_count;
        let pred_slice = graph.slice_axis(
            predicted_kernels,
            CHANNEL_AXIS,
            pred_channel_offset,
            group_count,
        )?;
        let pred_kernel = graph.reshape(&pred_slice, &[1, group_count, 1, block_size])?;

        let fixed_product = graph.binary(BinaryOperation::Multiply, &fixed_kernel, &shifted)?;
        let pred_product = graph.binary(BinaryOperation::Multiply, &pred_kernel, &shifted)?;
        let tap_sum = graph.binary(BinaryOperation::Add, &fixed_product, &pred_product)?;
        accumulator = Some(match accumulator {
            Some(previous) => graph.binary(BinaryOperation::Add, &previous, &tap_sum)?,
            None => tap_sum,
        });
    }

    let convolved = accumulator.ok_or(DFlashDrafterError::InvalidShape(
        "convolution kernel has no taps",
    ))?;
    Ok(graph.reshape(&convolved, &[1, shape.hidden_size, 1, block_size])?)
}

/// Shifts `[1, G, group_size, block_size]` right by `tap` tokens with leading zeros.
fn shifted_rows(
    graph: &mut MilGraph,
    grouped_rows: &GraphValue,
    tap: usize,
    group_count: usize,
    group_size: usize,
    block_size: usize,
) -> Result<GraphValue, DFlashDrafterError> {
    if tap == 0 {
        return Ok(grouped_rows.clone());
    }
    if tap >= block_size {
        let zeros = vec![0_u16; group_count * group_size * block_size];
        return Ok(graph.fp16_constant(&[1, group_count, group_size, block_size], &zeros)?);
    }
    let zeros = vec![0_u16; group_count * group_size * tap];
    let leading_zeros = graph.fp16_constant(&[1, group_count, group_size, tap], &zeros)?;
    let kept = graph.slice_axis(grouped_rows, TOKEN_AXIS, 0, block_size - tap)?;
    Ok(graph.concat(&[&leading_zeros, &kept], TOKEN_AXIS)?)
}
