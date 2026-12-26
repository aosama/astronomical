//! Metal kernel declarations and validated dispatchers for the Qwen-Image-2.1
//! VAE decoder (`vae_l2_norm` with optional fused `SiLU` and `vae_dup_up_3d`
//! channel-shuffle shortcut, issue #3536).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template::{dtype as dtype_arg, integer as int_arg};
use runtime_integration::MlxRuntime;

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN_IMAGE_21_VAE_DUP_UP_3D, ASTRO_FAMILY_QWEN_IMAGE_21_VAE_L2_NORM,
    is_supported_metal_activation_dtype, pop_metal_output,
};

use super::QwenImage21VaeError;

const L2_NORM_THREADS_PER_PIXEL: i32 = 64;
const DUP_UP_THREADGROUP_WIDTH: i32 = 64;

/// Pre-declared Metal kernels owned by [`super::QwenImage21VaeDecoder`].
pub(crate) struct QwenImage21VaeKernels {
    l2_norm: MlxMetalKernel,
    dup_up_3d: MlxMetalKernel,
    is_metal_available: bool,
}

impl std::fmt::Debug for QwenImage21VaeKernels {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("QwenImage21VaeKernels")
            .field("is_metal_available", &self.is_metal_available)
            .finish()
    }
}

/// Closed-form integer geometry for one `QwenImage21DupUp3D` (`first_chunk = true`) launch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DupUp3dParameters {
    pub(crate) output_channels: i32,
    pub(crate) factor: i32,
    pub(crate) temporal_offset: i32,
    pub(crate) channel_repeats: i32,
}

impl QwenImage21VaeKernels {
    pub(crate) fn declare() -> Result<Self, QwenImage21VaeError> {
        Ok(Self {
            l2_norm: declare_metal_kernel(&ASTRO_FAMILY_QWEN_IMAGE_21_VAE_L2_NORM, &[])?,
            dup_up_3d: declare_metal_kernel(&ASTRO_FAMILY_QWEN_IMAGE_21_VAE_DUP_UP_3D, &[])?,
            is_metal_available: mlx_bridge::metal_is_available().unwrap_or(false),
        })
    }

    #[must_use]
    pub(crate) const fn is_metal_available(&self) -> bool {
        self.is_metal_available
    }

    /// Runs fused FP32-accumulated L2 channel norm (+ optional `SiLU`) over `NHWC` input.
    pub(crate) fn l2_norm(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
        gamma_float32: &MlxArray,
        params_l2_floor_and_scale: &MlxArray,
        expected_channels: usize,
        apply_silu: bool,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        let [batch, height, width, channels] = validate_l2_norm_inputs(
            input,
            gamma_float32,
            params_l2_floor_and_scale,
            expected_channels,
        )?;
        let pixel_count = height
            .checked_mul(width)
            .ok_or_else(|| QwenImage21VaeError::invalid_geometry("VAE L2 norm pixel overflow"))?;
        let dtype = input.dtype();
        let templates = [
            dtype_arg("T", dtype),
            int_arg("C", channels),
            int_arg("APPLY_SILU", i32::from(apply_silu)),
        ];
        let mut outputs = runtime.apply_metal_kernel(
            &self.l2_norm,
            &[input, gamma_float32, params_l2_floor_and_scale],
            &[MlxMetalKernelOutput::new(
                vec![batch, height, width, channels],
                dtype,
            )],
            [L2_NORM_THREADS_PER_PIXEL, pixel_count, batch],
            [L2_NORM_THREADS_PER_PIXEL, 1, 1],
            &templates,
        )?;
        pop_metal_output(&mut outputs, "vae_l2_norm").map_err(QwenImage21VaeError::Mlx)
    }

    /// Runs single-pass `QwenImage21DupUp3D` (`first_chunk = true`) spatial 2x upsample + shuffle.
    pub(crate) fn dup_up_3d(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
        parameters: DupUp3dParameters,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        let [batch, in_h, in_w, in_c] = validate_dup_up_inputs(input, parameters)?;
        let out_h = in_h
            .checked_mul(2)
            .ok_or_else(|| QwenImage21VaeError::invalid_geometry("dup-up row overflow"))?;
        let out_w = in_w
            .checked_mul(2)
            .ok_or_else(|| QwenImage21VaeError::invalid_geometry("dup-up column overflow"))?;
        let out_pixels = out_h
            .checked_mul(out_w)
            .ok_or_else(|| QwenImage21VaeError::invalid_geometry("dup-up pixel count overflow"))?;
        let out_c = parameters.output_channels;
        let geometry = runtime.array_from_i32(
            &[
                in_h,
                in_w,
                in_c,
                out_c,
                parameters.factor,
                parameters.temporal_offset,
                parameters.channel_repeats,
            ],
            &[7],
        )?;
        let grid_x = ((out_c + DUP_UP_THREADGROUP_WIDTH - 1) / DUP_UP_THREADGROUP_WIDTH)
            * DUP_UP_THREADGROUP_WIDTH;
        let dtype = input.dtype();
        let templates = [dtype_arg("T", dtype)];
        let mut outputs = runtime.apply_metal_kernel(
            &self.dup_up_3d,
            &[input, &geometry],
            &[MlxMetalKernelOutput::new(
                vec![batch, out_h, out_w, out_c],
                dtype,
            )],
            [grid_x, out_pixels, batch],
            [DUP_UP_THREADGROUP_WIDTH, 1, 1],
            &templates,
        )?;
        pop_metal_output(&mut outputs, "vae_dup_up_3d").map_err(QwenImage21VaeError::Mlx)
    }
}

fn is_supported_vae_channel_width(channels: i32) -> bool {
    matches!(channels, 144 | 288 | 576 | 1152)
}

fn validate_l2_norm_inputs(
    input: &MlxArray,
    gamma_float32: &MlxArray,
    params: &MlxArray,
    expected_channels: usize,
) -> Result<[i32; 4], QwenImage21VaeError> {
    if !is_supported_metal_activation_dtype(input.dtype()) {
        return Err(QwenImage21VaeError::invalid_geometry(
            "vae_l2_norm supports BFloat16 and Float32 activations",
        ));
    }
    let shape = input.shape();
    let expected_c = i32::try_from(expected_channels)
        .map_err(|_| QwenImage21VaeError::invalid_geometry("channel count overflow"))?;
    if shape.len() != 4
        || shape[0] <= 0
        || shape[1] <= 0
        || shape[2] <= 0
        || shape[3] != expected_c
        || !is_supported_vae_channel_width(expected_c)
    {
        return Err(QwenImage21VaeError::invalid_geometry(format!(
            "vae_l2_norm expects NHWC with supported channels {expected_channels}, received {shape:?}"
        )));
    }
    if gamma_float32.dtype() != MlxDtype::Float32 || gamma_float32.shape() != [expected_c] {
        return Err(QwenImage21VaeError::invalid_geometry(
            "vae_l2_norm requires Float32 gamma matching channels",
        ));
    }
    if params.dtype() != MlxDtype::Float32 || params.shape() != [2] {
        return Err(QwenImage21VaeError::invalid_geometry(
            "vae_l2_norm requires Float32 [2] params",
        ));
    }
    Ok([shape[0], shape[1], shape[2], shape[3]])
}

fn validate_dup_up_inputs(
    input: &MlxArray,
    parameters: DupUp3dParameters,
) -> Result<[i32; 4], QwenImage21VaeError> {
    if !is_supported_metal_activation_dtype(input.dtype()) {
        return Err(QwenImage21VaeError::invalid_geometry(
            "vae_dup_up_3d supports BFloat16 and Float32 activations",
        ));
    }
    let shape = input.shape();
    if shape.len() != 4 || shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0 || shape[3] <= 0 {
        return Err(QwenImage21VaeError::invalid_geometry(format!(
            "vae_dup_up_3d expects positive 4D NHWC tensor, received {shape:?}"
        )));
    }
    if parameters.output_channels <= 0
        || parameters.channel_repeats <= 0
        || parameters.output_channels * parameters.factor != shape[3] * parameters.channel_repeats
    {
        return Err(QwenImage21VaeError::invalid_geometry(
            "vae_dup_up_3d channel factor mismatch",
        ));
    }
    Ok([shape[0], shape[1], shape[2], shape[3]])
}

#[cfg(test)]
#[path = "fused_vae_kernels_tests.rs"]
mod fused_vae_kernels_tests;
