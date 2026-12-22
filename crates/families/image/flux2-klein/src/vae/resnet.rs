//! FLUX.2 decoder residual block with explicit optional channel projection,
//! backed by `image_generation::mlx_vae_primitives::VaeResnetBlock`.

use image_generation::mlx_vae_primitives::{VaeEvaluationMode, VaeResnetBlock};
use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use crate::tensor_store::Flux2KleinTensorStore;

use super::{Flux2KleinChannelLastConv2d, Flux2KleinGroupNorm, Flux2KleinVaeError};

#[derive(Debug)]
pub(super) struct Flux2KleinVaeResnetBlock(VaeResnetBlock<Flux2KleinGroupNorm>);

impl Flux2KleinVaeResnetBlock {
    pub(super) fn load(
        runtime: &MlxRuntime,
        vae_store: &Flux2KleinTensorStore,
        prefix: &str,
        input_channels: usize,
        output_channels: usize,
    ) -> Result<Self, Flux2KleinVaeError> {
        let block = VaeResnetBlock::load_with(
            prefix,
            input_channels,
            output_channels,
            |norm_prefix, channels| {
                Flux2KleinGroupNorm::load(runtime, vae_store, norm_prefix, channels)
            },
            |conv_prefix, conv_input_channels, conv_output_channels, kernel_edge, padding| {
                Flux2KleinChannelLastConv2d::load(
                    runtime,
                    vae_store,
                    conv_prefix,
                    conv_input_channels,
                    conv_output_channels,
                    kernel_edge,
                    padding,
                )
                .map(Flux2KleinChannelLastConv2d::into_inner)
            },
        )?;
        Ok(Self(block))
    }

    pub(super) fn forward(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, Flux2KleinVaeError> {
        self.0.forward(runtime, input, VaeEvaluationMode::Lazy)
    }
}
