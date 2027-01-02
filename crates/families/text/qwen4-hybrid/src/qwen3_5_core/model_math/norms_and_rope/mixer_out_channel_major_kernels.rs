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
    ASTRO_FAMILY_QWEN4_HYBRID_ATTENTION_GATE_CHANNEL_MAJOR_FP16,
    ASTRO_FAMILY_QWEN4_HYBRID_CHANNEL_MAJOR_FP16_UNIT_SCALE,
    ASTRO_FAMILY_QWEN4_HYBRID_CHANNEL_MAJOR_TILES_TO_TOKEN_MAJOR,
    ASTRO_FAMILY_QWEN4_HYBRID_RMS_NORM_GATED_OUTPUT_CHANNEL_MAJOR_FP16,
    ASTRO_FAMILY_QWEN4_HYBRID_TOKEN_MAJOR_ROW_PEAKS,
    ASTRO_FAMILY_QWEN4_HYBRID_TOKEN_MAJOR_TO_CHANNEL_MAJOR_FP16,
};

use model_primitives::fused_norm_rope_gate::validate_rms_norm_gated_output_inputs;

/// Bundled inputs for fused GDN per-head RMSNorm + output-gate Metal launches.
pub struct GdnRmsNormGateRequest<'a> {
    pub recurrent_output: &'a MlxArray,
    pub output_gate: &'a MlxArray,
    pub norm_weight: &'a MlxArray,
    pub uses_sigmoid_gate: bool,
    pub gate_column_offset: i32,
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
    token_major_row_peaks: MlxMetalKernel,
    token_major_to_channel_major_fp16: MlxMetalKernel,
    unit_scale_placeholder: MlxArray,
    residual_placeholder_bf16: MlxArray,
    residual_placeholder_fp16: MlxArray,
    residual_placeholder_fp32: MlxArray,
    is_metal_available: bool,
}

impl MixerOutChannelMajorKernels {
    pub fn declare(runtime: &MlxRuntime) -> Result<Self, MlxRuntimeError> {
        let rms_norm_gated_output_channel_major_fp16 = declare_metal_kernel(
            &ASTRO_FAMILY_QWEN4_HYBRID_RMS_NORM_GATED_OUTPUT_CHANNEL_MAJOR_FP16,
            &[],
        )?;
        let attention_gate_channel_major_fp16 = declare_metal_kernel(
            &ASTRO_FAMILY_QWEN4_HYBRID_ATTENTION_GATE_CHANNEL_MAJOR_FP16,
            &[],
        )?;
        let channel_major_fp16_unit_scale = declare_metal_kernel(
            &ASTRO_FAMILY_QWEN4_HYBRID_CHANNEL_MAJOR_FP16_UNIT_SCALE,
            &[],
        )?;
        let channel_major_tiles_to_token_major = declare_metal_kernel(
            &ASTRO_FAMILY_QWEN4_HYBRID_CHANNEL_MAJOR_TILES_TO_TOKEN_MAJOR,
            &[],
        )?;
        let token_major_row_peaks =
            declare_metal_kernel(&ASTRO_FAMILY_QWEN4_HYBRID_TOKEN_MAJOR_ROW_PEAKS, &[])?;
        let token_major_to_channel_major_fp16 = declare_metal_kernel(
            &ASTRO_FAMILY_QWEN4_HYBRID_TOKEN_MAJOR_TO_CHANNEL_MAJOR_FP16,
            &[],
        )?;
        let unit_scale_placeholder = runtime.array_from_f32(&[1.0], &[1])?;
        let residual_placeholder_fp32 = runtime.zeros(&[1], MlxDtype::Float32)?;
        let residual_placeholder_bf16 = runtime.zeros(&[1], MlxDtype::BFloat16)?;
        let residual_placeholder_fp16 = runtime.zeros(&[1], MlxDtype::Float16)?;
        runtime.evaluate_arrays(&[
            &unit_scale_placeholder,
            &residual_placeholder_fp32,
            &residual_placeholder_bf16,
            &residual_placeholder_fp16,
        ])?;
        let is_metal_available = mlx_bridge::metal_is_available().unwrap_or(false);
        Ok(Self {
            rms_norm_gated_output_channel_major_fp16,
            attention_gate_channel_major_fp16,
            channel_major_fp16_unit_scale,
            channel_major_tiles_to_token_major,
            token_major_row_peaks,
            token_major_to_channel_major_fp16,
            unit_scale_placeholder,
            residual_placeholder_bf16,
            residual_placeholder_fp16,
            residual_placeholder_fp32,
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
        self.try_channel_major_tiles_to_token_major_with_residual(
            runtime,
            channel_major_fp16,
            token_peaks,
            None,
            result_dtype,
        )
    }

    /// Like [`Self::try_channel_major_tiles_to_token_major`], optionally fusing
    /// `residual + transposed` into the same Metal pass (`ADD_RESIDUAL = 1`) so
    /// combining ANE `Shared Expert` outputs with GPU routed-expert sums avoids
    /// writing an intermediate `[1, T, C]` buffer and launching a separate `add`.
    pub fn try_channel_major_tiles_to_token_major_with_residual(
        &self,
        runtime: &MlxRuntime,
        channel_major_fp16: &MlxArray,
        token_peaks: Option<&MlxArray>,
        residual: Option<&MlxArray>,
        result_dtype: MlxDtype,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let Some((tile_count, channel_count, tile_width, total_tokens)) =
            self.validate_channel_major_fp16_tiles(channel_major_fp16, true)
        else {
            return Ok(None);
        };
        self.try_channel_major_tiles_to_token_major_with_valid_tokens(
            runtime,
            channel_major_fp16,
            token_peaks,
            residual,
            total_tokens,
            result_dtype,
            (tile_count, channel_count, tile_width, total_tokens),
        )
    }

    /// Like [`Self::try_channel_major_tiles_to_token_major_with_residual`],
    /// truncating any zero-padded tail tokens on the final ANE tile directly
    /// inside the Metal store loop (`0 < valid_tokens <= tile_count * tile_width`)
    /// so non-multiple-of-512 prompts emit `[1, valid_tokens, C]` with zero
    /// GPU fallback matmuls and zero `concatenate_axis` copies.
    pub fn try_channel_major_tiles_to_token_major_for_valid_tokens(
        &self,
        runtime: &MlxRuntime,
        channel_major_fp16: &MlxArray,
        token_peaks: Option<&MlxArray>,
        residual: Option<&MlxArray>,
        valid_tokens: i32,
        result_dtype: MlxDtype,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let Some(geometry) = self.validate_channel_major_fp16_tiles(channel_major_fp16, true)
        else {
            return Ok(None);
        };
        self.try_channel_major_tiles_to_token_major_with_valid_tokens(
            runtime,
            channel_major_fp16,
            token_peaks,
            residual,
            valid_tokens,
            result_dtype,
            geometry,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_channel_major_tiles_to_token_major_with_valid_tokens(
        &self,
        runtime: &MlxRuntime,
        channel_major_fp16: &MlxArray,
        token_peaks: Option<&MlxArray>,
        residual: Option<&MlxArray>,
        valid_tokens: i32,
        result_dtype: MlxDtype,
        (tile_count, channel_count, tile_width, total_tokens): (i32, i32, i32, i32),
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        if valid_tokens <= 0 || valid_tokens > total_tokens {
            return Ok(None);
        }
        let Some(residual_placeholder) = self.residual_placeholder_for_dtype(result_dtype) else {
            return Ok(None);
        };
        if let Some(peaks) = token_peaks
            && (peaks.dtype() != MlxDtype::Float32 || peaks.shape() != [tile_count, tile_width])
        {
            return Ok(None);
        }
        let (residual_arg, add_residual) = match residual {
            Some(res) => {
                if res.dtype() != result_dtype || res.shape() != [1, valid_tokens, channel_count] {
                    return Ok(None);
                }
                (res, 1)
            }
            None => (residual_placeholder, 0),
        };
        let (peaks_arg, apply_scale) = match token_peaks {
            Some(peaks) => (peaks, 1),
            None => (&self.unit_scale_placeholder, 0),
        };
        let valid_tokens_param = runtime.array_from_i32(&[valid_tokens], &[1])?;
        let token_blocks = (valid_tokens + TILE_BLOCK_SIZE - 1) / TILE_BLOCK_SIZE;
        let mut outputs = runtime.apply_metal_kernel(
            &self.channel_major_tiles_to_token_major,
            &[
                channel_major_fp16,
                peaks_arg,
                residual_arg,
                &valid_tokens_param,
            ],
            &[MlxMetalKernelOutput::new(
                vec![1, valid_tokens, channel_count],
                result_dtype,
            )],
            [
                THREADGROUP_THREADS,
                token_blocks,
                channel_count / TILE_BLOCK_SIZE,
            ],
            [THREADGROUP_THREADS, 1, 1],
            &[
                dtype_arg("OUT_T", result_dtype),
                int_arg("TILE_WIDTH", tile_width),
                int_arg("APPLY_TOKEN_SCALE", apply_scale),
                int_arg("ADD_RESIDUAL", add_residual),
            ],
        )?;
        Ok(outputs.pop())
    }

    fn residual_placeholder_for_dtype(&self, dtype: MlxDtype) -> Option<&MlxArray> {
        match dtype {
            MlxDtype::BFloat16 => Some(&self.residual_placeholder_bf16),
            MlxDtype::Float16 => Some(&self.residual_placeholder_fp16),
            MlxDtype::Float32 => Some(&self.residual_placeholder_fp32),
            _ => None,
        }
    }

    /// Transposes and casts token-major `[1, valid_tokens, C]` into contiguous
    /// zero-padded `[ceil(valid_tokens / tile_width), C, tile_width]` `Float16`
    /// in one coalesced Metal pass, optionally fusing per-token dynamic peak
    /// extraction and `[-1, 1]` rescaling for `PreScaledW8A8` (issue #3662).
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
        let minimum_tokens = (tile_width / 2).max(TILE_BLOCK_SIZE);
        if total_tokens < minimum_tokens
            || channel_count <= 0
            || channel_count % TILE_BLOCK_SIZE != 0
        {
            return Ok(None);
        }
        let tile_count = (total_tokens + tile_width - 1) / tile_width;
        let padded_tokens = tile_count * tile_width;
        let token_peaks = if compute_unit_scale {
            let mut peak_outputs = runtime.apply_metal_kernel(
                &self.token_major_row_peaks,
                &[token_major],
                &[MlxMetalKernelOutput::new(
                    vec![tile_count, tile_width],
                    MlxDtype::Float32,
                )],
                [THREADGROUP_THREADS, padded_tokens / 8, 1],
                [THREADGROUP_THREADS, 1, 1],
                &[dtype_arg("IN_T", token_major.dtype())],
            )?;
            let Some(peaks) = peak_outputs.pop() else {
                return Ok(None);
            };
            Some(peaks)
        } else {
            None
        };
        let peaks_arg = token_peaks.as_ref().unwrap_or(&self.unit_scale_placeholder);
        let mut outputs = runtime.apply_metal_kernel(
            &self.token_major_to_channel_major_fp16,
            &[token_major, peaks_arg],
            &[MlxMetalKernelOutput::new(
                vec![tile_count, channel_count, tile_width],
                MlxDtype::Float16,
            )],
            [
                THREADGROUP_THREADS,
                padded_tokens / TILE_BLOCK_SIZE,
                channel_count / TILE_BLOCK_SIZE,
            ],
            [THREADGROUP_THREADS, 1, 1],
            &[
                dtype_arg("IN_T", token_major.dtype()),
                int_arg("TILE_WIDTH", tile_width),
                int_arg("COMPUTE_UNIT_SCALE", i32::from(compute_unit_scale)),
            ],
        )?;
        let Some(channel_major_fp16) = outputs.pop() else {
            return Ok(None);
        };
        Ok(Some((channel_major_fp16, token_peaks)))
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
