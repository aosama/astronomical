//! Single-head spatial self-attention for the Qwen-Image-2.1 VAE middle block.
//!
//! Port of `QwenImage21AttentionBlock`: RMS-normalize, project to fused Q/K/V with one 1×1
//! convolution, attend across the `H*W` positions of the (single) frame with one head, project
//! back with a second 1×1 convolution, and add the identity.

use image_generation::mlx_vae_primitives::{
    VaeActivationNorm, apply_single_head_spatial_attention, validate_nhwc_channels,
};
use runtime_integration::{MlxRuntime, MlxSafetensors};

use super::QwenImage21VaeError;
use super::convolution::QwenImage21VaeSpatialConv;
use super::rms_norm::QwenImage21VaeRmsNorm;
use mlx_bridge::MlxArray;

#[derive(Debug)]
pub(super) struct QwenImage21VaeAttentionBlock {
    channels: usize,
    norm: QwenImage21VaeRmsNorm,
    fused_query_key_value: QwenImage21VaeSpatialConv,
    output_projection: QwenImage21VaeSpatialConv,
}

impl QwenImage21VaeAttentionBlock {
    pub(super) fn load(
        runtime: &MlxRuntime,
        tensors: &MlxSafetensors,
        prefix: &str,
        channels: usize,
    ) -> Result<Self, QwenImage21VaeError> {
        Ok(Self {
            channels,
            norm: QwenImage21VaeRmsNorm::load(
                runtime,
                tensors,
                &format!("{prefix}.norm"),
                channels,
            )?,
            fused_query_key_value: QwenImage21VaeSpatialConv::load(
                tensors,
                &format!("{prefix}.to_qkv"),
                channels,
                channels * 3,
                1,
                0,
            )?,
            output_projection: QwenImage21VaeSpatialConv::load(
                tensors,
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
        let fused = self.fused_query_key_value.forward(runtime, &normalized)?;
        // The fused axis is ordered query, key, value — matching the reference `chunk(3, dim=-1)`.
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
        let projected = self.output_projection.forward(runtime, &attended_pixels)?;
        Ok(runtime.add(input, &projected)?)
    }
}
