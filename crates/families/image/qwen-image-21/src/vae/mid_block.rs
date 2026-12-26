//! Qwen-Image-2.1 VAE middle block: residual -> attention -> residual (#3536).

use image_generation::mlx_vae_primitives::VaeEvaluationMode;
use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use super::QwenImage21VaeError;
use super::attention::QwenImage21VaeAttentionBlock;
use super::resnet::{QwenImage21VaeLayerLoader, QwenImage21VaeResnetBlock};

#[derive(Debug)]
pub(super) struct QwenImage21VaeMidBlock {
    resnet_before_attention: QwenImage21VaeResnetBlock,
    attention: QwenImage21VaeAttentionBlock,
    resnet_after_attention: QwenImage21VaeResnetBlock,
}

impl QwenImage21VaeMidBlock {
    pub(super) fn load(
        loader: &QwenImage21VaeLayerLoader<'_>,
        prefix: &str,
        channels: usize,
    ) -> Result<Self, QwenImage21VaeError> {
        Ok(Self {
            resnet_before_attention: QwenImage21VaeResnetBlock::load(
                loader,
                &format!("{prefix}.resnets.0"),
                channels,
                channels,
            )?,
            attention: QwenImage21VaeAttentionBlock::load(
                loader,
                &format!("{prefix}.attentions.0"),
                channels,
            )?,
            resnet_after_attention: QwenImage21VaeResnetBlock::load(
                loader,
                &format!("{prefix}.resnets.1"),
                channels,
                channels,
            )?,
        })
    }

    pub(super) fn forward_resnet_before_attention(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        self.resnet_before_attention
            .forward(runtime, input, VaeEvaluationMode::Lazy)
    }

    pub(super) fn forward_attention(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        self.attention.forward(runtime, input)
    }

    pub(super) fn forward_resnet_after_attention(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        self.resnet_after_attention
            .forward(runtime, input, VaeEvaluationMode::Lazy)
    }
}
