//! Qwen-Image-2.1 decoder residual block: one shortcut plus two (RMS norm → SiLU → conv) stages,
//! backed by `image_generation::mlx_vae_primitives::VaeResnetBlock`.

use image_generation::mlx_vae_primitives::{
    ChannelLastConv2d, VaeEvaluationMode, VaeLayerLoader, VaeResnetBlock,
};
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxSafetensors};

use super::QwenImage21VaeError;
use super::convolution::QwenImage21VaeSpatialConv;
use super::rms_norm::QwenImage21VaeRmsNorm;

pub(super) struct QwenImage21VaeLayerLoader<'a> {
    runtime: &'a MlxRuntime,
    tensors: &'a MlxSafetensors,
}

impl<'a> QwenImage21VaeLayerLoader<'a> {
    pub(super) const fn new(runtime: &'a MlxRuntime, tensors: &'a MlxSafetensors) -> Self {
        Self { runtime, tensors }
    }
}

impl VaeLayerLoader for QwenImage21VaeLayerLoader<'_> {
    type Norm = QwenImage21VaeRmsNorm;
    type Error = QwenImage21VaeError;

    fn load_norm(&self, prefix: &str, channels: usize) -> Result<Self::Norm, Self::Error> {
        QwenImage21VaeRmsNorm::load(self.runtime, self.tensors, prefix, channels)
    }

    fn load_conv(
        &self,
        prefix: &str,
        input_channels: usize,
        output_channels: usize,
        kernel_edge: usize,
        padding: i32,
    ) -> Result<ChannelLastConv2d, Self::Error> {
        QwenImage21VaeSpatialConv::load(
            self.tensors,
            prefix,
            input_channels,
            output_channels,
            kernel_edge,
            padding,
        )
        .map(QwenImage21VaeSpatialConv::into_inner)
    }
}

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
        let loader = QwenImage21VaeLayerLoader::new(runtime, tensors);
        Ok(Self(VaeResnetBlock::load(
            &loader,
            prefix,
            input_channels,
            output_channels,
        )?))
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
