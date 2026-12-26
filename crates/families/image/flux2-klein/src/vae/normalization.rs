//! PyTorch-compatible 32-group GroupNorm (+ optional fused `SiLU`) over NHWC
//! activations, backed by chunked FP32-accumulated Metal kernels (#1915) with
//! a composed MLX fallback on non-Metal backends.

use std::rc::Rc;

use image_generation::impl_vae_activation_norm_from_apply;
use image_generation::mlx_vae_primitives::{
    finish_norm_with_optional_silu, validate_nhwc_channels,
};
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;

use crate::tensor_store::Flux2KleinTensorStore;

use super::Flux2KleinVaeError;
use super::convolution;
use super::fused_vae_kernels::Flux2KleinVaeKernels;

const GROUP_NORM_EPSILON: f32 = 1e-6;
const GROUP_COUNT: usize = 32;

#[derive(Debug)]
pub(super) struct Flux2KleinGroupNorm {
    channels: usize,
    weight_float32: MlxArray,
    bias_float32: MlxArray,
    kernels: Rc<Flux2KleinVaeKernels>,
}

impl Flux2KleinGroupNorm {
    pub(super) fn load(
        runtime: &MlxRuntime,
        vae_store: &Flux2KleinTensorStore,
        kernels: Rc<Flux2KleinVaeKernels>,
        prefix: &str,
        channels: usize,
    ) -> Result<Self, Flux2KleinVaeError> {
        if !channels.is_multiple_of(GROUP_COUNT) {
            return Err(Flux2KleinVaeError::latent_geometry(
                "GroupNorm channels must be divisible by 32",
            ));
        }
        let weight = vae_store.dense(runtime, &format!("{prefix}.weight"))?;
        let bias = vae_store.dense(runtime, &format!("{prefix}.bias"))?;
        convolution::validate_shape(prefix, "weight", &weight, &[channels])?;
        convolution::validate_shape(prefix, "bias", &bias, &[channels])?;
        Ok(Self {
            channels,
            weight_float32: runtime.astype(&weight, MlxDtype::Float32)?,
            bias_float32: runtime.astype(&bias, MlxDtype::Float32)?,
            kernels,
        })
    }

    fn apply(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
        apply_silu: bool,
    ) -> Result<MlxArray, Flux2KleinVaeError> {
        if self.kernels.is_metal_available() {
            return self.kernels.group_norm(
                runtime,
                input,
                &self.weight_float32,
                &self.bias_float32,
                self.channels,
                apply_silu,
            );
        }
        composed_group_norm_fallback(
            runtime,
            input,
            self.channels,
            &self.weight_float32,
            &self.bias_float32,
            apply_silu,
        )
    }
}

impl_vae_activation_norm_from_apply!(Flux2KleinGroupNorm, Flux2KleinVaeError);

fn normalize_grouped_rows(
    runtime: &MlxRuntime,
    input: &MlxArray,
    shape: [i32; 4],
    groups: i32,
    group_width: i32,
) -> Result<MlxArray, Flux2KleinVaeError> {
    let batch = shape[0];
    let spatial = shape[1]
        .checked_mul(shape[2])
        .ok_or_else(|| Flux2KleinVaeError::latent_geometry("GroupNorm spatial overflow"))?;
    let normalization_width = spatial
        .checked_mul(group_width)
        .ok_or_else(|| Flux2KleinVaeError::latent_geometry("GroupNorm width overflow"))?;
    let float_input = runtime.astype(input, MlxDtype::Float32)?;
    let grouped = runtime.reshape(&float_input, &[batch, spatial, groups, group_width])?;
    let pytorch_grouped = runtime.transpose_axes(&grouped, &[0, 2, 1, 3])?;
    let rows = runtime.reshape(&pytorch_grouped, &[batch, groups, normalization_width])?;
    let normalized_rows = runtime.layer_norm_without_weight_and_bias(&rows, GROUP_NORM_EPSILON)?;
    let grouped_output =
        runtime.reshape(&normalized_rows, &[batch, groups, spatial, group_width])?;
    let spatial_output = runtime.transpose_axes(&grouped_output, &[0, 2, 1, 3])?;
    Ok(runtime.reshape(&spatial_output, &shape)?)
}

pub(super) fn composed_group_norm_fallback(
    runtime: &MlxRuntime,
    input: &MlxArray,
    channels: usize,
    weight_float32: &MlxArray,
    bias_float32: &MlxArray,
    apply_silu: bool,
) -> Result<MlxArray, Flux2KleinVaeError> {
    let shape = validate_nhwc_channels(input, channels, "GroupNorm")?;
    let groups = convolution::as_i32(GROUP_COUNT, "GroupNorm group count")?;
    let group_width = convolution::as_i32(channels / GROUP_COUNT, "GroupNorm group width")?;
    let normalized = normalize_grouped_rows(runtime, input, shape, groups, group_width)?;
    let scaled = runtime.multiply(&normalized, weight_float32)?;
    let affine_float32 = runtime.add(&scaled, bias_float32)?;
    Ok(finish_norm_with_optional_silu(
        runtime,
        &affine_float32,
        input.dtype(),
        apply_silu,
    )?)
}
