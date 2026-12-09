//! Composed MLX reference implementations for Flash-Next / Qwen 4 lane mixing,
//! sigmoid output gating, and dilated depthwise 1D convolution + SiLU.
//!
//! Used both as the fallback path when fused Metal kernels are disabled or
//! declined and as the GPU startup parity oracle in `lane_mixing_proof`.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

/// `[.., lanes * hidden]` viewed as `[.., lanes, hidden]`.
pub(super) fn lane_split_shape(shape: &[i32], lane_count: i32, hidden_size: i32) -> Vec<i32> {
    let mut lane_shape = shape[..shape.len() - 1].to_vec();
    lane_shape.extend([lane_count, hidden_size]);
    lane_shape
}

pub(super) fn composed_lane_read(
    runtime: &MlxRuntime,
    raw_lane_weights: &MlxArray,
    normalized: &MlxArray,
    lane_count: i32,
    hidden_size: i32,
) -> Result<MlxArray, TextExecutionError> {
    let lane_weights = runtime.sigmoid(raw_lane_weights)?;
    let lane_shape = lane_split_shape(&normalized.shape(), lane_count, hidden_size);
    let weighted_lanes = runtime.multiply(
        &runtime.reshape(&lane_weights, &lane_shape)?,
        &runtime.reshape(normalized, &lane_shape)?,
    )?;
    Ok(runtime.mean_axis(&weighted_lanes, -2, false)?)
}

pub(super) fn composed_lane_mix_gate(
    runtime: &MlxRuntime,
    projected_down: &MlxArray,
    lane_count: i32,
) -> Result<MlxArray, TextExecutionError> {
    Ok(runtime.silu(&runtime.multiply_scalar(projected_down, 1.0 / lane_count as f32)?)?)
}

pub(super) fn composed_lane_write_back_weights(
    runtime: &MlxRuntime,
    scores: &MlxArray,
    lane_count: i32,
) -> Result<MlxArray, TextExecutionError> {
    let scaled = runtime.multiply_scalar(scores, 1.0 / lane_count as f32)?;
    Ok(runtime.multiply_scalar(&runtime.sigmoid(&scaled)?, 2.0)?)
}

pub(super) fn composed_write_back(
    runtime: &MlxRuntime,
    lanes: &MlxArray,
    block_output: &MlxArray,
    lane_weights: &MlxArray,
) -> Result<MlxArray, TextExecutionError> {
    let block_output = runtime.expand_dims(block_output, -2)?;
    let weights = runtime.expand_dims(lane_weights, -1)?;
    let injected = runtime.multiply(&block_output, &weights)?;
    Ok(runtime.add(lanes, &runtime.reshape(&injected, &lanes.shape())?)?)
}

pub(super) fn composed_precise_sigmoid_gate(
    runtime: &MlxRuntime,
    normalized_output: &MlxArray,
    output_gate: &MlxArray,
) -> Result<MlxArray, TextExecutionError> {
    let float32 = mlx_bridge::MlxDtype::Float32;
    let gate = runtime.sigmoid(&runtime.astype(output_gate, float32)?)?;
    let gated = runtime.multiply(&runtime.astype(normalized_output, float32)?, &gate)?;
    Ok(runtime.astype(&gated, output_gate.dtype())?)
}

pub(super) fn composed_dilated_depthwise_conv1d_silu(
    runtime: &MlxRuntime,
    convolution_input: &MlxArray,
    convolution_weight: &MlxArray,
    dilation: i32,
) -> Result<MlxArray, TextExecutionError> {
    let channel_count = convolution_input.shape()[2];
    let convolved = runtime.conv1d(
        convolution_input,
        convolution_weight,
        1,
        0,
        dilation,
        channel_count,
    )?;
    Ok(runtime.silu(&convolved)?)
}
