//! Phonon's causal convolutions over `[length, channels]`, as Mimi's
//! streaming convolutions behave on a whole utterance that started from
//! silence: each output depends only on the past.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;

use speech::speech_models::checkpoint_tensors::CheckpointTensors;
use speech::speech_models::mlx_layers::conv1d_ops::{
    UnbatchedConv1dGeometry, add_optional_bias, apply_unbatched_conv_transpose1d,
    apply_unbatched_conv1d,
};
use speech::speech_models::mlx_layers::convolution_weight_layout::{
    convolution_weight_for_mlx, transposed_convolution_weight_for_mlx,
};
use speech::speech_models::speech_model_error::SpeechModelError;

/// How one causal convolution slides.
#[derive(Clone, Copy)]
pub struct CausalGeometry {
    pub stride: i32,
    pub dilation: i32,
    pub groups: i32,
}

impl CausalGeometry {
    pub const PLAIN: Self = Self {
        stride: 1,
        dilation: 1,
        groups: 1,
    };

    const fn as_unbatched_zero_padded(self) -> UnbatchedConv1dGeometry {
        UnbatchedConv1dGeometry {
            stride: self.stride,
            padding: 0,
            dilation: self.dilation,
            groups: self.groups,
        }
    }
}

/// Zeros pad the start by the kernel's reach less the stride, which is what
/// a streaming convolution's zero-initialised history amounts to.
pub struct CausalConv1d {
    /// `[out, kernel, in / groups]`.
    weight: MlxArray,
    bias: Option<MlxArray>,
    geometry: CausalGeometry,
    left_padding: i32,
}

impl CausalConv1d {
    pub fn load(
        checkpoint: &CheckpointTensors<'_>,
        prefix: &str,
        geometry: CausalGeometry,
    ) -> Result<Self, SpeechModelError> {
        let pytorch_weight = checkpoint.tensor(&format!("{prefix}.weight"))?;
        let kernel_size = pytorch_weight.shape()[2];
        let kernel_reach = (kernel_size - 1) * geometry.dilation + 1;
        Ok(Self {
            weight: convolution_weight_for_mlx(checkpoint.runtime, &pytorch_weight)?,
            bias: checkpoint.optional_tensor(&format!("{prefix}.bias"))?,
            geometry,
            left_padding: kernel_reach - geometry.stride,
        })
    }

    pub fn forward(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, SpeechModelError> {
        let channel_count = input.shape()[1];
        let padded = if self.left_padding > 0 {
            let silence = runtime.zeros(&[self.left_padding, channel_count], MlxDtype::Float32)?;
            runtime.concatenate_axis(&[&silence, input], 0)?
        } else {
            input.retain()?
        };
        apply_unbatched_conv1d(
            runtime,
            &padded,
            &self.weight,
            self.bias.as_ref(),
            self.geometry.as_unbatched_zero_padded(),
        )
    }
}

/// Every input step adds `kernel` samples starting at `step * stride`; the
/// last `kernel - stride` samples, which a stream would still be waiting to
/// complete, are dropped, so the output is exactly `stride` times as long.
pub struct CausalConvTranspose1d {
    /// `[out, kernel, in / groups]`.
    weight: MlxArray,
    bias: Option<MlxArray>,
    stride: i32,
    groups: i32,
}

impl CausalConvTranspose1d {
    pub fn load(
        checkpoint: &CheckpointTensors<'_>,
        prefix: &str,
        stride: i32,
        groups: i32,
    ) -> Result<Self, SpeechModelError> {
        let pytorch_weight = checkpoint.tensor(&format!("{prefix}.weight"))?;
        Ok(Self {
            weight: transposed_convolution_weight_for_mlx(
                checkpoint.runtime,
                &pytorch_weight,
                groups,
            )?,
            bias: checkpoint.optional_tensor(&format!("{prefix}.bias"))?,
            stride,
            groups,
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
            UnbatchedConv1dGeometry {
                stride: self.stride,
                padding: 0,
                dilation: 1,
                groups: self.groups,
            },
            0,
        )?;
        let kept_length = input.shape()[0] * self.stride;
        let channel_count = upsampled.shape()[1];
        let kept = runtime.slice(&upsampled, &[0, 0], &[kept_length, channel_count], &[1, 1])?;
        add_optional_bias(runtime, &kept, self.bias.as_ref())
    }
}

#[cfg(test)]
#[path = "causal_convolutions_tests.rs"]
mod tests;
