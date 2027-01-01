//! Composed MLX reference implementations for Flash-Next / Qwen 4 lane mixing,
//! sigmoid output gating, and dilated depthwise 1D convolution + SiLU.
//!
//! Used both as the fallback path when fused Metal kernels are disabled or
//! declined and as the GPU startup parity oracle in `lane_mixing_proof`.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use super::centered_norm::grouped_rms_norm;
use super::lane_mixing_kernels::{LaneMixingKernels, are_all_bfloat16};
use crate::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt as _;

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

/// The lane mixers' element-wise steps: one fused kernel each once the
/// model has proven the kernels on this GPU, otherwise MLX's own primitives.
impl crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef<'_> {
    /// The fused kernels when they are enabled and every operand is the
    /// dtype they are proven for.
    pub(super) fn lane_mixing_kernels_for(
        &self,
        operands: &[&MlxArray],
    ) -> Option<&LaneMixingKernels> {
        if !are_all_bfloat16(operands) {
            return None;
        }
        self.lane_mixing_kernels()
    }

    /// Grouped RMS norm through the fused Metal kernel when proven on this GPU,
    /// falling back to composed MLX primitives otherwise.
    pub fn grouped_rms_norm_or_composed(
        &self,
        norm_input: &MlxArray,
        norm_scale: &MlxArray,
        group_width: i32,
        epsilon: f32,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(kernels) = self.lane_mixing_kernels()
            && let Some(fused_normalized) = kernels.grouped_rms_norm(
                &self.runtime,
                norm_input,
                norm_scale,
                group_width,
                epsilon,
            )?
        {
            return Ok(fused_normalized);
        }
        grouped_rms_norm(&self.runtime, norm_input, norm_scale, group_width, epsilon)
    }

    /// `bfloat16(float32(normalized_output) * sigmoid(float32(output_gate)))`
    /// through the fused Metal kernel when proven, or composed MLX primitives.
    pub fn precise_sigmoid_gate_or_composed(
        &self,
        normalized_output: &MlxArray,
        output_gate: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(kernels) = self.lane_mixing_kernels_for(&[normalized_output, output_gate])
            && let Some(gated) =
                kernels.precise_sigmoid_gate(&self.runtime, normalized_output, output_gate)?
        {
            return Ok(gated);
        }
        composed_precise_sigmoid_gate(&self.runtime, normalized_output, output_gate)
    }

    /// Causal dilated depthwise 1D convolution + SiLU through the fused Metal
    /// kernel when proven, or MLX `conv1d` + `silu` otherwise.
    pub fn dilated_depthwise_conv1d_silu_or_composed(
        &self,
        convolution_input: &MlxArray,
        convolution_weight: &MlxArray,
        dilation: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(kernels) =
            self.lane_mixing_kernels_for(&[convolution_input, convolution_weight])
            && let Some(convolved) = kernels.dilated_depthwise_conv1d_silu(
                &self.runtime,
                convolution_input,
                convolution_weight,
                dilation,
            )?
        {
            return Ok(convolved);
        }
        composed_dilated_depthwise_conv1d_silu(
            &self.runtime,
            convolution_input,
            convolution_weight,
            dilation,
        )
    }

    pub(super) fn fused_or_composed_lane_read(
        &self,
        raw_lane_weights: &MlxArray,
        normalized: &MlxArray,
        lane_count: i32,
        hidden_size: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        match self.lane_mixing_kernels_for(&[raw_lane_weights, normalized]) {
            Some(kernels) => Ok(kernels.read_lanes(
                &self.runtime,
                raw_lane_weights,
                normalized,
                lane_count,
                hidden_size,
            )?),
            None => composed_lane_read(
                &self.runtime,
                raw_lane_weights,
                normalized,
                lane_count,
                hidden_size,
            ),
        }
    }

    /// `silu(projected_down / lanes)`.
    pub(super) fn lane_mix_gate(
        &self,
        projected_down: &MlxArray,
        lane_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        match self.lane_mixing_kernels_for(&[projected_down]) {
            Some(kernels) => Ok(kernels.mix_gate(&self.runtime, projected_down)?),
            None => composed_lane_mix_gate(&self.runtime, projected_down, lane_count),
        }
    }

    /// `2 * sigmoid(scores / lanes)`: a lane may take up to twice the output.
    pub(super) fn lane_write_back_weights(
        &self,
        scores: &MlxArray,
        lane_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        match self.lane_mixing_kernels_for(&[scores]) {
            Some(kernels) => Ok(kernels.write_back_weights(&self.runtime, scores)?),
            None => composed_lane_write_back_weights(&self.runtime, scores, lane_count),
        }
    }
}
