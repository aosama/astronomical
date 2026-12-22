//! Kokoro's convolutions over `[length, channels]`, padded symmetrically as
//! StyleTTS2 and HiFi-GAN pad them (each output sees past and future).

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use speech::speech_models::checkpoint_tensors::CheckpointTensors;
use speech::speech_models::mlx_layers::conv1d_ops::{
    UnbatchedConv1dGeometry, apply_unbatched_conv_transpose1d, apply_unbatched_conv1d,
};
use speech::speech_models::mlx_layers::convolution_weight_layout::{
    convolution_weight_for_mlx, pytorch_convolution_weight, transposed_convolution_weight_for_mlx,
};
use speech::speech_models::speech_model_error::SpeechModelError;

/// How one convolution slides: stride, symmetric padding, dilation, groups.
#[derive(Clone, Copy)]
pub struct ConvolutionGeometry {
    pub stride: i32,
    pub padding: i32,
    pub dilation: i32,
    pub groups: i32,
}

impl ConvolutionGeometry {
    /// Stride 1, the padding that keeps the length, no grouping.
    pub fn same_length(kernel_size: i32, dilation: i32) -> Self {
        Self {
            stride: 1,
            padding: (kernel_size * dilation - dilation) / 2,
            dilation,
            groups: 1,
        }
    }

    const fn as_unbatched(self) -> UnbatchedConv1dGeometry {
        UnbatchedConv1dGeometry {
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            groups: self.groups,
        }
    }
}

pub struct KokoroConv1d {
    /// `[out, kernel, in / groups]`.
    weight: MlxArray,
    bias: Option<MlxArray>,
    geometry: ConvolutionGeometry,
}

impl KokoroConv1d {
    pub fn load(
        checkpoint: &CheckpointTensors<'_>,
        prefix: &str,
        geometry: ConvolutionGeometry,
    ) -> Result<Self, SpeechModelError> {
        let pytorch_weight = pytorch_convolution_weight(checkpoint, prefix)?;
        Ok(Self {
            weight: convolution_weight_for_mlx(checkpoint.runtime, &pytorch_weight)?,
            bias: checkpoint.optional_tensor(&format!("{prefix}.bias"))?,
            geometry,
        })
    }

    pub fn forward(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, SpeechModelError> {
        apply_unbatched_conv1d(
            runtime,
            input,
            &self.weight,
            self.bias.as_ref(),
            self.geometry.as_unbatched(),
        )
    }
}

/// A transposed convolution (upsampling) with PyTorch's padding semantics.
pub struct KokoroConvTranspose1d {
    /// `[out, kernel, in / groups]`.
    weight: MlxArray,
    bias: MlxArray,
    geometry: ConvolutionGeometry,
    output_padding: i32,
}

impl KokoroConvTranspose1d {
    pub fn load(
        checkpoint: &CheckpointTensors<'_>,
        prefix: &str,
        geometry: ConvolutionGeometry,
        output_padding: i32,
    ) -> Result<Self, SpeechModelError> {
        let pytorch_weight = pytorch_convolution_weight(checkpoint, prefix)?;
        Ok(Self {
            weight: transposed_convolution_weight_for_mlx(
                checkpoint.runtime,
                &pytorch_weight,
                geometry.groups,
            )?,
            bias: checkpoint.tensor(&format!("{prefix}.bias"))?,
            geometry,
            output_padding,
        })
    }

    pub fn forward(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, SpeechModelError> {
        let upsampled = apply_unbatched_conv_transpose1d(
            runtime,
            input,
            &self.weight,
            self.geometry.as_unbatched(),
            self.output_padding,
        )?;
        Ok(runtime.add(&upsampled, &self.bias)?)
    }
}
