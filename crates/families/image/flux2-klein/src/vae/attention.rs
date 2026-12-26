//! One-head spatial self-attention using MLX fused scaled dot-product attention.

use std::rc::Rc;

use image_generation::mlx_vae_primitives::{
    VaeActivationNorm, apply_single_head_spatial_attention, validate_nhwc_channels,
};
use runtime_integration::MlxRuntime;

use crate::tensor_store::Flux2KleinTensorStore;

use super::fused_vae_kernels::Flux2KleinVaeKernels;
use super::{Flux2KleinChannelLastConv2d, Flux2KleinGroupNorm, Flux2KleinVaeError};
use mlx_bridge::MlxArray;

#[derive(Debug)]
pub(super) struct Flux2KleinVaeMiddleAttention {
    channels: usize,
    group_norm: Flux2KleinGroupNorm,
    query: Flux2KleinChannelLastConv2d,
    key: Flux2KleinChannelLastConv2d,
    value: Flux2KleinChannelLastConv2d,
    output: Flux2KleinChannelLastConv2d,
}

impl Flux2KleinVaeMiddleAttention {
    pub(super) fn load(
        runtime: &MlxRuntime,
        vae_store: &Flux2KleinTensorStore,
        kernels: Rc<Flux2KleinVaeKernels>,
        prefix: &str,
        channels: usize,
    ) -> Result<Self, Flux2KleinVaeError> {
        Ok(Self {
            channels,
            group_norm: Flux2KleinGroupNorm::load(
                runtime,
                vae_store,
                kernels,
                &format!("{prefix}.group_norm"),
                channels,
            )?,
            query: Flux2KleinChannelLastConv2d::load_linear_as_pointwise(
                runtime,
                vae_store,
                &format!("{prefix}.to_q"),
                channels,
            )?,
            key: Flux2KleinChannelLastConv2d::load_linear_as_pointwise(
                runtime,
                vae_store,
                &format!("{prefix}.to_k"),
                channels,
            )?,
            value: Flux2KleinChannelLastConv2d::load_linear_as_pointwise(
                runtime,
                vae_store,
                &format!("{prefix}.to_v"),
                channels,
            )?,
            output: Flux2KleinChannelLastConv2d::load_linear_as_pointwise(
                runtime,
                vae_store,
                &format!("{prefix}.to_out.0"),
                channels,
            )?,
        })
    }

    pub(super) fn forward(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, Flux2KleinVaeError> {
        let shape = validate_nhwc_channels(input, self.channels, "middle attention")?;
        let normalized = self.group_norm.forward(runtime, input)?;
        let query = self.query.forward(runtime, &normalized)?;
        let key = self.key.forward(runtime, &normalized)?;
        let value = self.value.forward(runtime, &normalized)?;
        let attended = apply_single_head_spatial_attention(
            runtime,
            &query,
            &key,
            &value,
            shape,
            self.channels,
        )?;
        let projected = self.output.forward(runtime, &attended)?;
        Ok(runtime.add(input, &projected)?)
    }
}
