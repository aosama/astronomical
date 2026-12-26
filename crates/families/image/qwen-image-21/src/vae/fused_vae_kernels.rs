//! Metal kernel declarations and validated dispatchers for the Qwen-Image-2.1
//! VAE decoder (`vae_l2_norm` with optional fused `SiLU` and `vae_dup_up_3d`
//! channel-shuffle shortcut, issue #3536).

use image_generation::mlx_vae_primitives::{
    VaeMetalKernelPair, dispatch_nhwc_norm_apply_kernel, validate_metal_f32_vector,
    validate_metal_nhwc_norm_inputs,
};
use mlx_bridge::{MlxArray, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template::dtype as dtype_arg;
use runtime_integration::MlxRuntime;

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN_IMAGE_21_VAE_DUP_UP_3D, ASTRO_FAMILY_QWEN_IMAGE_21_VAE_L2_NORM,
    is_supported_metal_activation_dtype, pop_metal_output,
};

use super::QwenImage21VaeError;

const L2_NORM_THREADS_PER_PIXEL: i32 = 64;
const DUP_UP_THREADGROUP_WIDTH: i32 = 64;

/// Pre-declared Metal kernels owned by [`super::QwenImage21VaeDecoder`].
#[derive(Debug)]
pub(crate) struct QwenImage21VaeKernels(VaeMetalKernelPair);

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
        Ok(Self(VaeMetalKernelPair::from_declared(
            "QwenImage21VaeKernels",
            declare_metal_kernel(&ASTRO_FAMILY_QWEN_IMAGE_21_VAE_L2_NORM, &[])?,
            declare_metal_kernel(&ASTRO_FAMILY_QWEN_IMAGE_21_VAE_DUP_UP_3D, &[])?,
        )))
    }

    pub(crate) const fn is_metal_available(&self) -> bool {
        self.0.is_metal_available()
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
        dispatch_nhwc_norm_apply_kernel(
            runtime,
            self.0.primary(),
            &[input, gamma_float32, params_l2_floor_and_scale],
            [batch, height, width, channels],
            dtype,
            apply_silu,
            [L2_NORM_THREADS_PER_PIXEL, pixel_count, batch],
            [L2_NORM_THREADS_PER_PIXEL, 1, 1],
            "vae_l2_norm",
        )
        .map_err(QwenImage21VaeError::Mlx)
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
            self.0.secondary(),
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

const SUPPORTED_VAE_CHANNEL_WIDTHS: &[i32] = &[144, 288, 576, 1152];

fn validate_l2_norm_inputs(
    input: &MlxArray,
    gamma_float32: &MlxArray,
    params: &MlxArray,
    expected_channels: usize,
) -> Result<[i32; 4], QwenImage21VaeError> {
    let shape = validate_metal_nhwc_norm_inputs(
        input,
        expected_channels,
        SUPPORTED_VAE_CHANNEL_WIDTHS,
        "vae_l2_norm",
    )?;
    validate_metal_f32_vector(gamma_float32, shape[3], "gamma", "vae_l2_norm")?;
    validate_metal_f32_vector(params, 2, "params", "vae_l2_norm")?;
    Ok(shape)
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
