//! Qwen4 multi-lane HyperConnection residual arithmetic, grouped Float32 RMSNorm, and dilated Conv1d.

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype};

use crate::error::Qwen4NgramCompilerError;
use crate::weights::HyperConnectionWeights;

/// Block input and per-lane write-back weights produced by one HyperConnection read.
pub struct HyperConnectionRead {
    pub block_input: MlxArray,
    pub write_back_weights: MlxArray,
}

/// Normalizes `input` over groups of `group_width` features in Float32, scaling by `scale` (`1 + deviation`).
pub fn grouped_rms_norm(
    context: &MlxBindingsContext,
    input: &MlxArray,
    scale: &MlxArray,
    group_width: i32,
    epsilon: f32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let input_shape = input.shape();
    let total_width = *input_shape.last().unwrap_or(&group_width);
    let group_count = total_width / group_width;
    let mut grouped_shape = input_shape[..input_shape.len() - 1].to_vec();
    grouped_shape.extend([group_count, group_width]);
    let widened = context.astype(input, MlxDtype::Float32)?;
    let grouped = context.reshape(&widened, &grouped_shape)?;
    let mean_sq = context.mean_axis(&context.square(&grouped)?, -1, true)?;
    let eps_scalar = context.full(&[], epsilon, MlxDtype::Float32)?;
    let inv_rms = context.rsqrt(&context.add(&mean_sq, &eps_scalar)?)?;
    let normed = context.multiply(&grouped, &inv_rms)?;
    let shaped_scale = context.reshape(scale, &[group_count, group_width])?;
    let scaled = context.multiply(&normed, &shaped_scale)?;
    let flat = context.reshape(&scaled, &input_shape)?;
    Ok(context.astype(&flat, input.dtype())?)
}

/// Duplicates `[batch, tokens, hidden]` across `lane_count` initial residual lanes.
pub fn lanes_from_embeddings(
    context: &MlxBindingsContext,
    embeddings: &MlxArray,
    lane_count: usize,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let repeated_refs = vec![embeddings; lane_count];
    Ok(context.concatenate_axis(&repeated_refs, -1)?)
}

/// Mixes `lanes` into a single-stream `[batch, tokens, hidden]` state.
pub fn read_lanes_single(
    context: &MlxBindingsContext,
    lanes: &MlxArray,
    connection: &HyperConnectionWeights,
    lane_count: i32,
    hidden_size: i32,
    epsilon: f32,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let normalized =
        grouped_rms_norm(context, lanes, &connection.norm_scale, hidden_size, epsilon)?;
    let down = connection.mix_down.apply(context, &normalized)?;
    let mix = context.silu(&context.multiply_scalar(&down, 1.0 / lane_count as f32)?)?;
    let up_logits = connection.mix_up.apply(context, &mix)?;
    let up_weights = context.sigmoid(&up_logits)?;
    let norm_shape = normalized.shape();
    let mut split_shape = norm_shape[..norm_shape.len() - 1].to_vec();
    split_shape.extend([lane_count, hidden_size]);
    let weighted = context.multiply(
        &context.reshape(&up_weights, &split_shape)?,
        &context.reshape(&normalized, &split_shape)?,
    )?;
    let block_input = context.mean_axis(&weighted, -2, false)?;
    Ok((block_input, normalized))
}

/// Reads `lanes` for an interior decoder block and computes `2 * sigmoid(scores / L)` write-back weights.
pub fn read_lanes_for_block(
    context: &MlxBindingsContext,
    lanes: &MlxArray,
    connection: &HyperConnectionWeights,
    lane_count: i32,
    hidden_size: i32,
    epsilon: f32,
) -> Result<HyperConnectionRead, Qwen4NgramCompilerError> {
    let (block_input, normalized) =
        read_lanes_single(context, lanes, connection, lane_count, hidden_size, epsilon)?;
    let write_back_proj =
        connection
            .write_back
            .as_ref()
            .ok_or_else(|| Qwen4NgramCompilerError::InvalidInput {
                reason: "decoder HyperConnection missing block_inject_weight".to_owned(),
            })?;
    let raw_scores = write_back_proj.apply(context, &normalized)?;
    let scaled_scores = context.multiply_scalar(&raw_scores, 1.0 / lane_count as f32)?;
    let write_back_weights = context.multiply_scalar(&context.sigmoid(&scaled_scores)?, 2.0)?;
    Ok(HyperConnectionRead {
        block_input,
        write_back_weights,
    })
}

/// Adds `block_output` weighted by `write_back_weights` onto `lanes`.
pub fn write_back_to_lanes(
    context: &MlxBindingsContext,
    lanes: &MlxArray,
    block_output: &MlxArray,
    write_back_weights: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let expanded_out = context.expand_dims(block_output, -2)?;
    let expanded_weights = context.expand_dims(write_back_weights, -1)?;
    let delta = context.multiply(&expanded_out, &expanded_weights)?;
    Ok(context.add(lanes, &context.reshape(&delta, &lanes.shape())?)?)
}

/// Computes `astype(float32(normalized) * sigmoid(float32(gate)), gate.dtype())`.
pub fn precise_sigmoid_gate(
    context: &MlxBindingsContext,
    normalized_output: &MlxArray,
    output_gate: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let gate_f32 = context.sigmoid(&context.astype(output_gate, MlxDtype::Float32)?)?;
    let prod_f32 = context.multiply(
        &context.astype(normalized_output, MlxDtype::Float32)?,
        &gate_f32,
    )?;
    Ok(context.astype(&prod_f32, output_gate.dtype())?)
}

/// Applies causal dilated depthwise 1D convolution followed by `SiLU`.
pub fn dilated_depthwise_conv1d_silu(
    context: &MlxBindingsContext,
    conv_input: &MlxArray,
    conv_weight: &MlxArray,
    dilation: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let channel_count = conv_input.shape()[2];
    let weight_cast = if conv_weight.dtype() == conv_input.dtype() {
        conv_weight.retain()?
    } else {
        context.astype(conv_weight, conv_input.dtype())?
    };
    let convolved = context.conv1d(conv_input, &weight_cast, 1, 0, dilation, channel_count)?;
    Ok(context.silu(&convolved)?)
}

/// Slices the trailing axis `[.., start..end]` of a 3-D or 4-D tensor.
pub fn slice_last_axis(
    context: &MlxBindingsContext,
    tensor: &MlxArray,
    start: i32,
    end: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let shape = tensor.shape();
    let rank = shape.len();
    let mut starts = vec![0_i32; rank];
    let mut stops = shape;
    let strides = vec![1_i32; rank];
    starts[rank - 1] = start;
    stops[rank - 1] = end;
    Ok(context.slice(tensor, &starts, &stops, &strides)?)
}
