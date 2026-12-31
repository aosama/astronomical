//! Zero-transpose channel-major fp16 Metal launchers for Apple Neural Engine
//! `Mixer OUT` Thermal Offload Mode (#3661):
//! 1. GDN per-head RMSNorm + SiLU/Sigmoid output gate -> `[tile_count, H_V * D, TILE_WIDTH]` fp16
//! 2. Full-attention head-merge + sigmoid output gate -> `[tile_count, H * D, TILE_WIDTH]` fp16
//! 3. Coalesced per-token dynamic peak extraction + `[-1, 1]` fp16 rescaling for `PreScaledW8A8`
//! 4. Bank-conflict-free channel-major `[tile_count, C, TILE_WIDTH]` fp16 ->
//!    token-major `[1, tile_count * TILE_WIDTH, C]` `OUT_T` transpose+cast
//!    with optional fused per-token peak restoration

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template::{dtype as dtype_arg, integer as int_arg};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN_MODEL_CORE_ATTENTION_GATE_CHANNEL_MAJOR_FP16,
    ASTRO_FAMILY_QWEN_MODEL_CORE_CHANNEL_MAJOR_FP16_UNIT_SCALE,
    ASTRO_FAMILY_QWEN_MODEL_CORE_CHANNEL_MAJOR_TILES_TO_TOKEN_MAJOR,
    ASTRO_FAMILY_QWEN_MODEL_CORE_RMS_NORM_GATED_OUTPUT_CHANNEL_MAJOR_FP16,
    ASTRO_FAMILY_QWEN_MODEL_CORE_TOKEN_MAJOR_TO_CHANNEL_MAJOR_FP16,
};

/// Bundled inputs for fused GDN per-head RMSNorm + output-gate Metal launches.
pub struct GdnRmsNormGateRequest<'a> {
    pub recurrent_output: &'a MlxArray,
    pub output_gate: &'a MlxArray,
    pub norm_weight: &'a MlxArray,
    pub uses_sigmoid_gate: bool,
    pub gate_column_offset: i32,
}

/// Validated 4D GDN recurrent output + output gate + norm weight geometry shared
/// by both token-major (`fused_norm_rope_and_gate`) and channel-major ANE
/// (`mixer_out_channel_major_kernels`) launches.
pub(super) struct ValidatedRmsNormGatedOutputGeometry {
    pub(super) token_count: i32,
    pub(super) value_heads: i32,
    pub(super) head_dim: i32,
    pub(super) total_channels: i32,
    pub(super) activation_dtype: MlxDtype,
    pub(super) weight_dtype: MlxDtype,
}

pub(super) fn validate_rms_norm_gated_output_inputs(
    recurrent_output: &MlxArray,
    output_gate: &MlxArray,
    norm_weight: &MlxArray,
    gate_column_offset: i32,
    require_same_weight_dtype: bool,
    max_unfused_tokens: Option<i32>,
) -> Option<ValidatedRmsNormGatedOutputGeometry> {
    let rec_shape = recurrent_output.shape();
    let (token_count, value_heads, head_dim) =
        parse_recurrent_output_shape(&rec_shape, gate_column_offset)?;
    let total_channels = value_heads.checked_mul(head_dim)?;
    let gate_shape = output_gate.shape();
    let gate_layout_ok = is_valid_rms_norm_gate_layout(
        &gate_shape,
        &rec_shape,
        token_count,
        total_channels,
        gate_column_offset,
        max_unfused_tokens,
    );
    let activation_dtype = recurrent_output.dtype();
    let weight_dtype = norm_weight.dtype();
    let dtypes_ok = are_valid_rms_norm_dtypes(
        activation_dtype,
        output_gate.dtype(),
        weight_dtype,
        require_same_weight_dtype,
    );
    if !gate_layout_ok || !dtypes_ok || norm_weight.shape() != [head_dim] {
        return None;
    }
    Some(ValidatedRmsNormGatedOutputGeometry {
        token_count,
        value_heads,
        head_dim,
        total_channels,
        activation_dtype,
        weight_dtype,
    })
}

fn parse_recurrent_output_shape(
    rec_shape: &[i32],
    gate_column_offset: i32,
) -> Option<(i32, i32, i32)> {
    if rec_shape.len() != 4 || rec_shape[0] != 1 || gate_column_offset < 0 {
        return None;
    }
    let (token_count, value_heads, head_dim) = (rec_shape[1], rec_shape[2], rec_shape[3]);
    if token_count <= 0 || value_heads <= 0 || head_dim <= 0 {
        return None;
    }
    Some((token_count, value_heads, head_dim))
}

fn is_valid_rms_norm_gate_layout(
    gate_shape: &[i32],
    rec_shape: &[i32],
    token_count: i32,
    total_channels: i32,
    gate_column_offset: i32,
    max_unfused_tokens: Option<i32>,
) -> bool {
    if gate_column_offset == 0 {
        return max_unfused_tokens.is_none_or(|limit| token_count <= limit)
            && gate_shape == rec_shape;
    }
    gate_column_offset
        .checked_add(total_channels)
        .is_some_and(|gate_end| {
            gate_shape.len() == 3
                && gate_shape[0] == 1
                && gate_shape[1] == token_count
                && gate_shape[2] >= gate_end
        })
}

fn are_valid_rms_norm_dtypes(
    activation_dtype: MlxDtype,
    gate_dtype: MlxDtype,
    weight_dtype: MlxDtype,
    require_same_weight_dtype: bool,
) -> bool {
    gate_dtype == activation_dtype
        && is_supported_float_dtype(activation_dtype)
        && is_supported_float_dtype(weight_dtype)
        && (!require_same_weight_dtype || weight_dtype == activation_dtype)
}

const TILE_BLOCK_SIZE: i32 = 32;
const THREADGROUP_THREADS: i32 = 256;

/// Pre-declared Metal kernels eliminating intermediate BF16 buffers and
/// uncoalesced 3D transposes around ANE `Mixer OUT` IOSurface handoffs.
#[derive(Debug)]
pub struct MixerOutChannelMajorKernels {
    rms_norm_gated_output_channel_major_fp16: MlxMetalKernel,
    attention_gate_channel_major_fp16: MlxMetalKernel,
    channel_major_fp16_unit_scale: MlxMetalKernel,
    channel_major_tiles_to_token_major: MlxMetalKernel,
    token_major_to_channel_major_fp16: MlxMetalKernel,
    unit_scale_placeholder: MlxArray,
    is_metal_available: bool,
}

impl MixerOutChannelMajorKernels {
    pub fn declare(runtime: &MlxRuntime) -> Result<Self, MlxRuntimeError> {
        let rms_norm_gated_output_channel_major_fp16 = declare_metal_kernel(
            &ASTRO_FAMILY_QWEN_MODEL_CORE_RMS_NORM_GATED_OUTPUT_CHANNEL_MAJOR_FP16,
            &[],
        )?;
        let attention_gate_channel_major_fp16 = declare_metal_kernel(
            &ASTRO_FAMILY_QWEN_MODEL_CORE_ATTENTION_GATE_CHANNEL_MAJOR_FP16,
            &[],
        )?;
        let channel_major_fp16_unit_scale = declare_metal_kernel(
            &ASTRO_FAMILY_QWEN_MODEL_CORE_CHANNEL_MAJOR_FP16_UNIT_SCALE,
            &[],
        )?;
        let channel_major_tiles_to_token_major = declare_metal_kernel(
            &ASTRO_FAMILY_QWEN_MODEL_CORE_CHANNEL_MAJOR_TILES_TO_TOKEN_MAJOR,
            &[],
        )?;
        let token_major_to_channel_major_fp16 = declare_metal_kernel(
            &ASTRO_FAMILY_QWEN_MODEL_CORE_TOKEN_MAJOR_TO_CHANNEL_MAJOR_FP16,
            &[],
        )?;
        let unit_scale_placeholder = runtime.array_from_f32(&[1.0], &[1])?;
        runtime.evaluate_arrays(&[&unit_scale_placeholder])?;
        let is_metal_available = mlx_bridge::metal_is_available().unwrap_or(false);
        Ok(Self {
            rms_norm_gated_output_channel_major_fp16,
            attention_gate_channel_major_fp16,
            channel_major_fp16_unit_scale,
            channel_major_tiles_to_token_major,
            token_major_to_channel_major_fp16,
            unit_scale_placeholder,
            is_metal_available,
        })
    }

    /// Runs fused GDN per-head RMSNorm + output gate directly into contiguous
    /// `[tile_count, H_V * D, tile_width]` `Float16` ready for ANE IOSurface
    /// transfer without an intermediate BF16 buffer or GPU transpose.
    pub fn try_rms_norm_gated_output_channel_major_fp16(
        &self,
        runtime: &MlxRuntime,
        epsilon_param: &MlxArray,
        request: &GdnRmsNormGateRequest<'_>,
        tile_width: i32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        if !self.is_metal_available || tile_width <= 0 || tile_width % TILE_BLOCK_SIZE != 0 {
            return Ok(None);
        }
        let Some(geometry) = validate_rms_norm_gated_output_inputs(
            request.recurrent_output,
            request.output_gate,
            request.norm_weight,
            request.gate_column_offset,
            false,
            None,
        ) else {
            return Ok(None);
        };
        if geometry.token_count % tile_width != 0 || geometry.head_dim % TILE_BLOCK_SIZE != 0 {
            return Ok(None);
        }
        let tile_count = geometry.token_count / tile_width;
        let token_blocks = geometry.token_count / TILE_BLOCK_SIZE;
        let mut outputs = runtime.apply_metal_kernel(
            &self.rms_norm_gated_output_channel_major_fp16,
            &[
                request.recurrent_output,
                request.output_gate,
                request.norm_weight,
                epsilon_param,
            ],
            &[MlxMetalKernelOutput::new(
                vec![tile_count, geometry.total_channels, tile_width],
                MlxDtype::Float16,
            )],
            [THREADGROUP_THREADS, token_blocks, geometry.value_heads],
            [THREADGROUP_THREADS, 1, 1],
            &[
                dtype_arg("T", geometry.activation_dtype),
                dtype_arg("TW", geometry.weight_dtype),
                int_arg("H_V", geometry.value_heads),
                int_arg("D", geometry.head_dim),
                int_arg("USE_SIGMOID", i32::from(request.uses_sigmoid_gate)),
                int_arg("GATE_COL_OFFSET", request.gate_column_offset),
                int_arg("TILE_WIDTH", tile_width),
            ],
        )?;
        Ok(outputs.pop())
    }

    /// Runs fused full-attention head-merge + sigmoid gate directly into
    /// contiguous `[tile_count, H * D, tile_width]` `Float16`.
    pub fn try_attention_gate_channel_major_fp16(
        &self,
        runtime: &MlxRuntime,
        attended: &MlxArray,
        output_gate: &MlxArray,
        tile_width: i32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        if !self.is_metal_available || tile_width <= 0 || tile_width % TILE_BLOCK_SIZE != 0 {
            return Ok(None);
        }
        let attended_shape = attended.shape();
        if attended_shape.len() != 4 || attended_shape[0] != 1 {
            return Ok(None);
        }
        let (head_count, token_count, head_dim) =
            (attended_shape[1], attended_shape[2], attended_shape[3]);
        if head_count <= 0
            || token_count <= 0
            || token_count % tile_width != 0
            || head_dim <= 0
            || head_dim % TILE_BLOCK_SIZE != 0
        {
            return Ok(None);
        }
        let Some(total_channels) = head_count.checked_mul(head_dim) else {
            return Ok(None);
        };
        let activation_dtype = attended.dtype();
        if output_gate.shape() != [1, token_count, total_channels]
            || output_gate.dtype() != activation_dtype
            || !is_supported_float_dtype(activation_dtype)
        {
            return Ok(None);
        }
        let tile_count = token_count / tile_width;
        let token_blocks = token_count / TILE_BLOCK_SIZE;
        let channel_blocks = total_channels / TILE_BLOCK_SIZE;
        let mut outputs = runtime.apply_metal_kernel(
            &self.attention_gate_channel_major_fp16,
            &[attended, output_gate],
            &[MlxMetalKernelOutput::new(
                vec![tile_count, total_channels, tile_width],
                MlxDtype::Float16,
            )],
            [THREADGROUP_THREADS, token_blocks, channel_blocks],
            [THREADGROUP_THREADS, 1, 1],
            &[
                dtype_arg("T", activation_dtype),
                int_arg("H", head_count),
                int_arg("D", head_dim),
                int_arg("TILE_WIDTH", tile_width),
            ],
        )?;
        Ok(outputs.pop())
    }

    /// Computes per-token dynamic peak `max(max_c |x|, 2^-10)` and scales
    /// `[tile_count, C, tile_width]` `Float16` into `[-1, 1]` on GPU so the ANE
    /// executes `PreScaledW8A8` (`5` ops instead of `13`).
    pub fn try_channel_major_fp16_unit_scale(
        &self,
        runtime: &MlxRuntime,
        channel_major_fp16: &MlxArray,
    ) -> Result<Option<(MlxArray, MlxArray)>, MlxRuntimeError> {
        let Some((tile_count, channel_count, tile_width, total_tokens)) =
            self.validate_channel_major_fp16_tiles(channel_major_fp16, false)
        else {
            return Ok(None);
        };
        let mut outputs = runtime.apply_metal_kernel(
            &self.channel_major_fp16_unit_scale,
            &[channel_major_fp16],
            &[
                MlxMetalKernelOutput::new(
                    vec![tile_count, channel_count, tile_width],
                    MlxDtype::Float16,
                ),
                MlxMetalKernelOutput::new(vec![tile_count, tile_width], MlxDtype::Float32),
            ],
            [THREADGROUP_THREADS, total_tokens / TILE_BLOCK_SIZE, 1],
            [THREADGROUP_THREADS, 1, 1],
            &[int_arg("TILE_WIDTH", tile_width)],
        )?;
        let (Some(token_peaks), Some(unit_scaled)) = (outputs.pop(), outputs.pop()) else {
            return Ok(None);
        };
        Ok(Some((unit_scaled, token_peaks)))
    }

    /// Transposes and casts `[tile_count, C, tile_width]` `Float16` tiles into
    /// contiguous `[1, tile_count * tile_width, C]` `result_dtype` in one
    /// bank-conflict-free 32x32 Metal pass, optionally multiplying each token
    /// by `token_peaks` (`[tile_count, tile_width]` `Float32`) for `PreScaledW8A8`.
    pub fn try_channel_major_tiles_to_token_major(
        &self,
        runtime: &MlxRuntime,
        channel_major_fp16: &MlxArray,
        token_peaks: Option<&MlxArray>,
        result_dtype: MlxDtype,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        if !is_supported_float_dtype(result_dtype) {
            return Ok(None);
        }
        let Some((tile_count, channel_count, tile_width, total_tokens)) =
            self.validate_channel_major_fp16_tiles(channel_major_fp16, true)
        else {
            return Ok(None);
        };
        if let Some(peaks) = token_peaks
            && (peaks.dtype() != MlxDtype::Float32 || peaks.shape() != [tile_count, tile_width])
        {
            return Ok(None);
        }
        let (peaks_arg, apply_scale) = match token_peaks {
            Some(peaks) => (peaks, 1),
            None => (&self.unit_scale_placeholder, 0),
        };
        let mut outputs = runtime.apply_metal_kernel(
            &self.channel_major_tiles_to_token_major,
            &[channel_major_fp16, peaks_arg],
            &[MlxMetalKernelOutput::new(
                vec![1, total_tokens, channel_count],
                result_dtype,
            )],
            [
                THREADGROUP_THREADS,
                total_tokens / TILE_BLOCK_SIZE,
                channel_count / TILE_BLOCK_SIZE,
            ],
            [THREADGROUP_THREADS, 1, 1],
            &[
                dtype_arg("OUT_T", result_dtype),
                int_arg("TILE_WIDTH", tile_width),
                int_arg("APPLY_TOKEN_SCALE", apply_scale),
            ],
        )?;
        Ok(outputs.pop())
    }

    /// Transposes and casts token-major `[1, tile_count * tile_width, C]` into
    /// contiguous `[tile_count, C, tile_width]` `Float16` in one coalesced
    /// Metal pass, optionally fusing per-token dynamic peak extraction and
    /// `[-1, 1]` rescaling for `PreScaledW8A8` (issue #3662).
    pub fn try_token_major_to_channel_major_fp16(
        &self,
        runtime: &MlxRuntime,
        token_major: &MlxArray,
        tile_width: i32,
        compute_unit_scale: bool,
    ) -> Result<Option<(MlxArray, Option<MlxArray>)>, MlxRuntimeError> {
        if !self.is_metal_available
            || tile_width <= 0
            || tile_width % TILE_BLOCK_SIZE != 0
            || !is_supported_float_dtype(token_major.dtype())
        {
            return Ok(None);
        }
        let shape = token_major.shape();
        if shape.len() != 3 || shape[0] != 1 {
            return Ok(None);
        }
        let (total_tokens, channel_count) = (shape[1], shape[2]);
        if total_tokens <= 0
            || total_tokens % tile_width != 0
            || channel_count <= 0
            || channel_count % TILE_BLOCK_SIZE != 0
        {
            return Ok(None);
        }
        let tile_count = total_tokens / tile_width;
        let (grid_z, peaks_shape) = if compute_unit_scale {
            (1, vec![tile_count, tile_width])
        } else {
            (channel_count / TILE_BLOCK_SIZE, vec![1])
        };
        let mut outputs = runtime.apply_metal_kernel(
            &self.token_major_to_channel_major_fp16,
            &[token_major],
            &[
                MlxMetalKernelOutput::new(
                    vec![tile_count, channel_count, tile_width],
                    MlxDtype::Float16,
                ),
                MlxMetalKernelOutput::new(peaks_shape, MlxDtype::Float32),
            ],
            [THREADGROUP_THREADS, total_tokens / TILE_BLOCK_SIZE, grid_z],
            [THREADGROUP_THREADS, 1, 1],
            &[
                dtype_arg("IN_T", token_major.dtype()),
                int_arg("TILE_WIDTH", tile_width),
                int_arg("COMPUTE_UNIT_SCALE", i32::from(compute_unit_scale)),
            ],
        )?;
        let (Some(peaks_out), Some(channel_major_fp16)) = (outputs.pop(), outputs.pop()) else {
            return Ok(None);
        };
        Ok(Some((
            channel_major_fp16,
            compute_unit_scale.then_some(peaks_out),
        )))
    }

    fn validate_channel_major_fp16_tiles(
        &self,
        channel_major_fp16: &MlxArray,
        require_channel_block_multiple: bool,
    ) -> Option<(i32, i32, i32, i32)> {
        if !self.is_metal_available || channel_major_fp16.dtype() != MlxDtype::Float16 {
            return None;
        }
        let shape = channel_major_fp16.shape();
        if shape.len() != 3 {
            return None;
        }
        let (tile_count, channel_count, tile_width) = (shape[0], shape[1], shape[2]);
        if tile_count <= 0
            || channel_count <= 0
            || tile_width <= 0
            || tile_width % TILE_BLOCK_SIZE != 0
            || (require_channel_block_multiple && channel_count % TILE_BLOCK_SIZE != 0)
        {
            return None;
        }
        let total_tokens = tile_count.checked_mul(tile_width)?;
        Some((tile_count, channel_count, tile_width, total_tokens))
    }
}

const fn is_supported_float_dtype(dtype: MlxDtype) -> bool {
    matches!(
        dtype,
        MlxDtype::Float16 | MlxDtype::BFloat16 | MlxDtype::Float32
    )
}

#[cfg(test)]
#[path = "mixer_out_channel_major_kernels_tests.rs"]
mod mixer_out_channel_major_kernels_tests;
