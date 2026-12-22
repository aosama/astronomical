//! Channel-last MLX spatial convolution loading the reviewed artifact's MLX weights directly,
//! backed by `image_generation::mlx_vae_primitives::ChannelLastConv2d`.
//!
//! The reviewed `mlx-community` artifact stores every VAE convolution as `[out, kh, kw, in]`
//! (`mlx_format: true`), which is exactly the OHWI order MLX conv2d consumes, so no PyTorch
//! OIHW transpose is needed here (unlike the FLUX.2 Klein loader).

use image_generation::mlx_vae_primitives::{ChannelLastConv2d, VaeEvaluationMode};
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxSafetensors};

use super::QwenImage21VaeError;

/// A spatial (or pointwise) convolution over `NHWC` activations with `OHWI` weights.
#[derive(Debug)]
pub(super) struct QwenImage21VaeSpatialConv(ChannelLastConv2d);

impl QwenImage21VaeSpatialConv {
    pub(super) fn load(
        tensors: &MlxSafetensors,
        prefix: &str,
        input_channels: usize,
        output_channels: usize,
        kernel_edge: usize,
        padding: i32,
    ) -> Result<Self, QwenImage21VaeError> {
        let weight = tensors.tensor(&format!("{prefix}.weight"))?;
        let bias = tensors.tensor(&format!("{prefix}.bias"))?;
        Ok(Self(ChannelLastConv2d::from_ohwi_tensors(
            weight,
            bias,
            prefix,
            input_channels,
            output_channels,
            kernel_edge,
            padding,
        )?))
    }

    pub(super) fn into_inner(self) -> ChannelLastConv2d {
        self.0
    }

    pub(super) fn forward(
        &self,
        runtime: &MlxRuntime,
        channel_last_input: &MlxArray,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        // Convolution and bias are evaluated separately so the unbroadcast convolution result
        // releases before the bias broadcast exists — the decode's peak lives in these tensors.
        Ok(self.0.forward(
            runtime,
            channel_last_input,
            VaeEvaluationMode::EvaluateEachStage,
        )?)
    }
}
