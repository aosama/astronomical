//! Channel-last MLX convolution with one-time PyTorch weight-layout conversion,
//! backed by `image_generation::mlx_vae_primitives`.

use image_generation::mlx_vae_primitives::{ChannelLastConv2d, VaeEvaluationMode};
pub(super) use image_generation::mlx_vae_primitives::{
    dimension_as_i32 as as_i32, validate_tensor_shape as validate_shape,
};
use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use crate::tensor_store::Flux2KleinTensorStore;

use super::Flux2KleinVaeError;

#[derive(Debug)]
pub(super) struct Flux2KleinChannelLastConv2d(ChannelLastConv2d);

impl Flux2KleinChannelLastConv2d {
    pub(super) fn load(
        runtime: &MlxRuntime,
        vae_store: &Flux2KleinTensorStore,
        prefix: &str,
        input_channels: usize,
        output_channels: usize,
        kernel_edge: usize,
        padding: i32,
    ) -> Result<Self, Flux2KleinVaeError> {
        let pytorch_weight = vae_store.dense(runtime, &format!("{prefix}.weight"))?;
        let bias = vae_store.dense(runtime, &format!("{prefix}.bias"))?;
        Ok(Self(ChannelLastConv2d::from_oihw_tensors(
            runtime,
            &pytorch_weight,
            bias,
            prefix,
            input_channels,
            output_channels,
            kernel_edge,
            padding,
        )?))
    }

    pub(super) fn load_linear_as_pointwise(
        runtime: &MlxRuntime,
        vae_store: &Flux2KleinTensorStore,
        prefix: &str,
        channels: usize,
    ) -> Result<Self, Flux2KleinVaeError> {
        let linear_weight = vae_store.dense(runtime, &format!("{prefix}.weight"))?;
        let bias = vae_store.dense(runtime, &format!("{prefix}.bias"))?;
        Ok(Self(ChannelLastConv2d::from_linear_as_pointwise(
            runtime,
            &linear_weight,
            bias,
            prefix,
            channels,
        )?))
    }

    pub(super) fn into_inner(self) -> ChannelLastConv2d {
        self.0
    }

    pub(super) fn forward(
        &self,
        runtime: &MlxRuntime,
        channel_last_input: &MlxArray,
    ) -> Result<MlxArray, Flux2KleinVaeError> {
        Ok(self
            .0
            .forward(runtime, channel_last_input, VaeEvaluationMode::Lazy)?)
    }
}
