//! Channel-last MLX spatial convolution converting the reviewed artifact's F32
//! OHWI weights once at load time to `BFloat16` for 16-bit tensor-unit execution
//! under stage-bounded lazy evaluation (#3536).

use image_generation::mlx_vae_primitives::{
    ChannelLastConv2d, VaeEvaluationMode, validate_tensor_shape,
};
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxSafetensors};

use super::QwenImage21VaeError;

/// A spatial (or pointwise) convolution over `NHWC` BF16 activations with `OHWI` BF16 weights.
#[derive(Debug)]
pub(super) struct QwenImage21VaeSpatialConv(ChannelLastConv2d);

impl QwenImage21VaeSpatialConv {
    pub(super) fn load(
        runtime: &MlxRuntime,
        tensors: &MlxSafetensors,
        prefix: &str,
        input_channels: usize,
        output_channels: usize,
        kernel_edge: usize,
        padding: i32,
    ) -> Result<Self, QwenImage21VaeError> {
        let (weight_bf16, bias_bf16) = load_bf16_conv_tensors(
            runtime,
            tensors,
            prefix,
            [output_channels, kernel_edge, kernel_edge, input_channels],
        )?;
        Ok(Self(ChannelLastConv2d::from_ohwi_tensors(
            weight_bf16,
            bias_bf16,
            prefix,
            input_channels,
            output_channels,
            kernel_edge,
            padding,
        )?))
    }
}

fn load_bf16_conv_tensors(
    runtime: &MlxRuntime,
    tensors: &MlxSafetensors,
    prefix: &str,
    expected_weight_shape: [usize; 4],
) -> Result<(MlxArray, MlxArray), QwenImage21VaeError> {
    let weight_f32 = tensors.tensor(&format!("{prefix}.weight"))?;
    let bias_f32 = tensors.tensor(&format!("{prefix}.bias"))?;
    validate_tensor_shape(prefix, "weight", &weight_f32, &expected_weight_shape)?;
    validate_tensor_shape(prefix, "bias", &bias_f32, &[expected_weight_shape[0]])?;
    let weight_bf16 = runtime.astype(&weight_f32, MlxDtype::BFloat16)?;
    let bias_bf16 = runtime.astype(&bias_f32, MlxDtype::BFloat16)?;
    runtime.evaluate_arrays(&[&weight_bf16, &bias_bf16])?;
    Ok((weight_bf16, bias_bf16))
}

impl QwenImage21VaeSpatialConv {
    pub(super) fn into_inner(self) -> ChannelLastConv2d {
        self.0
    }

    pub(super) fn forward(
        &self,
        runtime: &MlxRuntime,
        channel_last_input: &MlxArray,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        Ok(self
            .0
            .forward(runtime, channel_last_input, VaeEvaluationMode::Lazy)?)
    }
}
