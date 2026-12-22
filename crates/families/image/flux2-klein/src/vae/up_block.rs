//! Three residual layers followed by optional nearest-neighbor upsampling and convolution,
//! backed by `image_generation::mlx_vae_primitives::VaeUpBlock`.

use image_generation::mlx_vae_primitives::{VaeEvaluationMode, VaeUpBlock};
use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use crate::tensor_store::Flux2KleinTensorStore;

use super::resnet::Flux2KleinVaeLayerLoader;
use super::{Flux2KleinGroupNorm, Flux2KleinVaeError};

#[derive(Debug)]
pub(super) struct Flux2KleinVaeUpBlock(VaeUpBlock<Flux2KleinGroupNorm>);

impl Flux2KleinVaeUpBlock {
    pub(super) fn load(
        runtime: &MlxRuntime,
        vae_store: &Flux2KleinTensorStore,
        block_index: usize,
        input_channels: usize,
        output_channels: usize,
        has_upsample: bool,
    ) -> Result<Self, Flux2KleinVaeError> {
        let loader = Flux2KleinVaeLayerLoader::new(runtime, vae_store);
        let upsampler_suffix = has_upsample.then_some("upsamplers.0.conv");
        Ok(Self(VaeUpBlock::load(
            &loader,
            block_index,
            input_channels,
            output_channels,
            upsampler_suffix,
        )?))
    }

    pub(super) fn forward(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, Flux2KleinVaeError> {
        self.0.forward(runtime, input, VaeEvaluationMode::Lazy)
    }
}
