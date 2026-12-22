//! Qwen-Image-2.1 decoder residual block: one shortcut plus two (RMS norm → SiLU → conv) stages,
//! backed by `image_generation::mlx_vae_primitives::VaeResnetBlock`.

use image_generation::mlx_vae_primitives::{VaeEvaluationMode, VaeResnetBlock};
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxSafetensors};

use super::QwenImage21VaeError;
use super::convolution::QwenImage21VaeSpatialConv;
use super::rms_norm::QwenImage21VaeRmsNorm;

#[derive(Debug)]
pub(super) struct QwenImage21VaeResnetBlock(VaeResnetBlock<QwenImage21VaeRmsNorm>);

impl QwenImage21VaeResnetBlock {
    pub(super) fn load(
        runtime: &MlxRuntime,
        tensors: &MlxSafetensors,
        prefix: &str,
        input_channels: usize,
        output_channels: usize,
    ) -> Result<Self, QwenImage21VaeError> {
        let block = VaeResnetBlock::load_with(
            prefix,
            input_channels,
            output_channels,
            |norm_prefix, channels| {
                QwenImage21VaeRmsNorm::load(runtime, tensors, norm_prefix, channels)
            },
            |conv_prefix, conv_input_channels, conv_output_channels, kernel_edge, padding| {
                QwenImage21VaeSpatialConv::load(
                    tensors,
                    conv_prefix,
                    conv_input_channels,
                    conv_output_channels,
                    kernel_edge,
                    padding,
                )
                .map(QwenImage21VaeSpatialConv::into_inner)
            },
        )?;
        Ok(Self(block))
    }

    /// Normalize → activate → convolve, twice, then add the shortcut.
    ///
    /// Every stage evaluates before the next one builds so peak full-resolution
    /// activations stay under the wired-memory ceiling.
    pub(super) fn forward(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        self.0
            .forward(runtime, input, VaeEvaluationMode::EvaluateEachStage)
    }
}
