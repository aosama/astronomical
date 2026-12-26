//! Single-head spatial self-attention for the Qwen-Image-2.1 VAE middle block (#3536).

use image_generation::mlx_vae_primitives::{
    ChannelLastConv2d, VaeActivationNorm, VaeEvaluationMode, VaeLayerLoader,
    apply_single_head_spatial_attention, validate_nhwc_channels,
};
use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use super::QwenImage21VaeError;
use super::resnet::QwenImage21VaeLayerLoader;
use super::rms_norm::QwenImage21VaeRmsNorm;

#[derive(Debug)]
pub(super) struct QwenImage21VaeAttentionBlock {
    channels: usize,
    norm: QwenImage21VaeRmsNorm,
    fused_query_key_value: ChannelLastConv2d,
    output_projection: ChannelLastConv2d,
}

impl QwenImage21VaeAttentionBlock {
    pub(super) fn load(
        loader: &QwenImage21VaeLayerLoader<'_>,
        prefix: &str,
        channels: usize,
    ) -> Result<Self, QwenImage21VaeError> {
        Ok(Self {
            channels,
            norm: loader.load_norm(&format!("{prefix}.norm"), channels)?,
            fused_query_key_value: loader.load_conv(
                &format!("{prefix}.to_qkv"),
                channels,
                channels * 3,
                1,
                0,
            )?,
            output_projection: loader.load_conv(
                &format!("{prefix}.proj"),
                channels,
                channels,
                1,
                0,
            )?,
        })
    }

    pub(super) fn forward(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        let shape = validate_nhwc_channels(input, self.channels, "attention")?;
        let [batch, height, width, channels] = shape;
        let normalized = self.norm.forward(runtime, input)?;
        let fused =
            self.fused_query_key_value
                .forward(runtime, &normalized, VaeEvaluationMode::Lazy)?;
        let query = runtime.slice(
            &fused,
            &[0, 0, 0, 0],
            &[batch, height, width, channels],
            &[1, 1, 1, 1],
        )?;
        let key = runtime.slice(
            &fused,
            &[0, 0, 0, channels],
            &[batch, height, width, 2 * channels],
            &[1, 1, 1, 1],
        )?;
        let value = runtime.slice(
            &fused,
            &[0, 0, 0, 2 * channels],
            &[batch, height, width, 3 * channels],
            &[1, 1, 1, 1],
        )?;
        let attended_pixels = apply_single_head_spatial_attention(
            runtime,
            &query,
            &key,
            &value,
            shape,
            self.channels,
        )?;
        let projected =
            self.output_projection
                .forward(runtime, &attended_pixels, VaeEvaluationMode::Lazy)?;
        Ok(runtime.add(input, &projected)?)
    }
}
