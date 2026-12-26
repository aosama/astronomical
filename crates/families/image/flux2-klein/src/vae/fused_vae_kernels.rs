//! Metal kernel declarations and validated dispatchers for the FLUX.2 Klein
//! VAE decoder's NHWC 32-group GroupNorm (+ optional fused `SiLU`, #1915).

use image_generation::mlx_vae_primitives::{
    VaeMetalKernelPair, dispatch_nhwc_norm_apply_kernel, validate_metal_f32_vector,
    validate_metal_nhwc_norm_inputs,
};
use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template::{dtype as dtype_arg, integer as int_arg};
use runtime_integration::MlxRuntime;

use crate::metal_kernels::{
    ASTRO_FAMILY_FLUX2_KLEIN_VAE_GROUP_NORM_APPLY, ASTRO_FAMILY_FLUX2_KLEIN_VAE_GROUP_NORM_STATS,
    pop_metal_output,
};

use super::Flux2KleinVaeError;

const GROUP_COUNT: i32 = 32;
const THREADGROUP_WIDTH: i32 = 256;
const MAX_STATS_CHUNKS: i32 = 256;
const GROUP_NORM_EPSILON: f32 = 1e-6;

/// Pre-declared Metal kernels owned by [`super::Flux2KleinVaeDecoder`].
#[derive(Debug)]
pub(crate) struct Flux2KleinVaeKernels(VaeMetalKernelPair);

impl Flux2KleinVaeKernels {
    pub(crate) fn declare() -> Result<Self, Flux2KleinVaeError> {
        Ok(Self(VaeMetalKernelPair::from_declared(
            "Flux2KleinVaeKernels",
            declare_metal_kernel(&ASTRO_FAMILY_FLUX2_KLEIN_VAE_GROUP_NORM_STATS, &[])?,
            declare_metal_kernel(&ASTRO_FAMILY_FLUX2_KLEIN_VAE_GROUP_NORM_APPLY, &[])?,
        )))
    }

    pub(crate) const fn is_metal_available(&self) -> bool {
        self.0.is_metal_available()
    }

    /// Runs two-pass coalesced FP32-accumulated NHWC 32-group GroupNorm (+ optional
    /// fused `SiLU`) without materializing a full-resolution FP32 copy or transpose.
    pub(crate) fn group_norm(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
        weight_float32: &MlxArray,
        bias_float32: &MlxArray,
        expected_channels: usize,
        apply_silu: bool,
    ) -> Result<MlxArray, Flux2KleinVaeError> {
        let [batch, height, width, channels] =
            validate_group_norm_inputs(input, weight_float32, bias_float32, expected_channels)?;
        let pixel_count = height
            .checked_mul(width)
            .ok_or_else(|| Flux2KleinVaeError::latent_geometry("GroupNorm pixel overflow"))?;
        let pixels_per_threadgroup = THREADGROUP_WIDTH / (channels / 4);
        let chunk_count = (pixel_count.saturating_add(pixels_per_threadgroup - 1)
            / pixels_per_threadgroup)
            .clamp(1, MAX_STATS_CHUNKS);
        let partial_stats =
            self.compute_partial_stats(runtime, input, batch, pixel_count, channels, chunk_count)?;
        let group_stats = reduce_partial_stats(runtime, &partial_stats, batch, chunk_count)?;
        self.apply_group_norm(
            runtime,
            input,
            &group_stats,
            weight_float32,
            bias_float32,
            [batch, height, width, channels],
            pixel_count,
            pixels_per_threadgroup,
            apply_silu,
        )
    }

    fn compute_partial_stats(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
        batch: i32,
        pixel_count: i32,
        channels: i32,
        chunk_count: i32,
    ) -> Result<MlxArray, Flux2KleinVaeError> {
        let params = runtime.array_from_i32(&[pixel_count, chunk_count], &[2])?;
        let templates = [dtype_arg("T", input.dtype()), int_arg("C", channels)];
        let grid_x = chunk_count
            .checked_mul(THREADGROUP_WIDTH)
            .ok_or_else(|| Flux2KleinVaeError::latent_geometry("GroupNorm stats grid overflow"))?;
        let mut outputs = runtime.apply_metal_kernel(
            self.0.primary(),
            &[input, &params],
            &[MlxMetalKernelOutput::new(
                vec![batch, GROUP_COUNT, chunk_count, 3],
                MlxDtype::Float32,
            )],
            [grid_x, 1, batch],
            [THREADGROUP_WIDTH, 1, 1],
            &templates,
        )?;
        pop_metal_output(&mut outputs, "vae_group_norm_stats").map_err(Flux2KleinVaeError::Mlx)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_group_norm(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
        group_stats: &MlxArray,
        weight_float32: &MlxArray,
        bias_float32: &MlxArray,
        shape: [i32; 4],
        pixel_count: i32,
        pixels_per_threadgroup: i32,
        apply_silu: bool,
    ) -> Result<MlxArray, Flux2KleinVaeError> {
        let batch = shape[0];
        let dtype = input.dtype();
        let params = runtime.array_from_i32(&[pixel_count], &[1])?;
        let grid_y =
            pixel_count.saturating_add(pixels_per_threadgroup - 1) / pixels_per_threadgroup;
        dispatch_nhwc_norm_apply_kernel(
            runtime,
            self.0.secondary(),
            &[input, group_stats, weight_float32, bias_float32, &params],
            shape,
            dtype,
            apply_silu,
            [THREADGROUP_WIDTH, grid_y, batch],
            [THREADGROUP_WIDTH, 1, 1],
            "vae_group_norm_apply",
        )
        .map_err(Flux2KleinVaeError::Mlx)
    }
}

fn slice_partial_stat_column(
    runtime: &MlxRuntime,
    partial_stats: &MlxArray,
    batch: i32,
    chunk_count: i32,
    column: i32,
) -> Result<MlxArray, Flux2KleinVaeError> {
    Ok(runtime.slice(
        partial_stats,
        &[0, 0, 0, column],
        &[batch, GROUP_COUNT, chunk_count, column + 1],
        &[1, 1, 1, 1],
    )?)
}

fn compute_shifted_global_mean(
    runtime: &MlxRuntime,
    count: &MlxArray,
    chunk_mean: &MlxArray,
    total_count: &MlxArray,
    batch: i32,
) -> Result<MlxArray, Flux2KleinVaeError> {
    // Anchor the cross-chunk mean reduction at chunk 0 so summing
    // `count * chunk_mean` stays accurate when activation means dwarf std.
    let origin_mean = runtime.slice(
        chunk_mean,
        &[0, 0, 0, 0],
        &[batch, GROUP_COUNT, 1, 1],
        &[1, 1, 1, 1],
    )?;
    let centered_chunk_mean = runtime.subtract(chunk_mean, &origin_mean)?;
    let weighted_delta =
        runtime.sum_axis(&runtime.multiply(count, &centered_chunk_mean)?, 2, true)?;
    Ok(runtime.add(&origin_mean, &runtime.divide(&weighted_delta, total_count)?)?)
}

fn compute_global_inv_std(
    runtime: &MlxRuntime,
    count: &MlxArray,
    chunk_mean: &MlxArray,
    chunk_m2: &MlxArray,
    global_mean: &MlxArray,
    total_count: &MlxArray,
) -> Result<MlxArray, Flux2KleinVaeError> {
    let mean_delta = runtime.subtract(chunk_mean, global_mean)?;
    let delta_squared = runtime.multiply(&mean_delta, &mean_delta)?;
    let shifted_m2 = runtime.add(chunk_m2, &runtime.multiply(count, &delta_squared)?)?;
    let global_m2 = runtime.sum_axis(&shifted_m2, 2, true)?;
    let variance = runtime.clip(&runtime.divide(&global_m2, total_count)?, 0.0, f32::MAX)?;
    let epsilon = runtime.full(&[], GROUP_NORM_EPSILON, MlxDtype::Float32)?;
    Ok(runtime.rsqrt(&runtime.add(&variance, &epsilon)?)?)
}

fn reduce_partial_stats(
    runtime: &MlxRuntime,
    partial_stats: &MlxArray,
    batch: i32,
    chunk_count: i32,
) -> Result<MlxArray, Flux2KleinVaeError> {
    let count = slice_partial_stat_column(runtime, partial_stats, batch, chunk_count, 0)?;
    let chunk_mean = slice_partial_stat_column(runtime, partial_stats, batch, chunk_count, 1)?;
    let chunk_m2 = slice_partial_stat_column(runtime, partial_stats, batch, chunk_count, 2)?;
    let total_count = runtime.sum_axis(&count, 2, true)?;
    let global_mean =
        compute_shifted_global_mean(runtime, &count, &chunk_mean, &total_count, batch)?;
    let inv_std = compute_global_inv_std(
        runtime,
        &count,
        &chunk_mean,
        &chunk_m2,
        &global_mean,
        &total_count,
    )?;
    let mean_flat = runtime.reshape(&global_mean, &[batch, GROUP_COUNT, 1])?;
    let inv_std_flat = runtime.reshape(&inv_std, &[batch, GROUP_COUNT, 1])?;
    Ok(runtime.concatenate_axis(&[&mean_flat, &inv_std_flat], 2)?)
}

const SUPPORTED_VAE_CHANNEL_WIDTHS: &[i32] = &[128, 256, 512];

fn validate_group_norm_inputs(
    input: &MlxArray,
    weight_float32: &MlxArray,
    bias_float32: &MlxArray,
    expected_channels: usize,
) -> Result<[i32; 4], Flux2KleinVaeError> {
    let shape = validate_metal_nhwc_norm_inputs(
        input,
        expected_channels,
        SUPPORTED_VAE_CHANNEL_WIDTHS,
        "vae_group_norm",
    )?;
    validate_metal_f32_vector(weight_float32, shape[3], "weight", "vae_group_norm")?;
    validate_metal_f32_vector(bias_float32, shape[3], "bias", "vae_group_norm")?;
    Ok(shape)
}

#[cfg(test)]
#[path = "fused_vae_kernels_tests.rs"]
mod fused_vae_kernels_tests;
