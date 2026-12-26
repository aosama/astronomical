//! FLUX.2 decoder residual block with explicit optional channel projection,
//! backed by `image_generation::mlx_vae_primitives::VaeResnetBlock`.

use std::rc::Rc;

use image_generation::mlx_vae_primitives::{
    ChannelLastConv2d, VaeEvaluationMode, VaeLayerLoader, VaeResnetBlock,
};
use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use crate::tensor_store::Flux2KleinTensorStore;

use super::fused_vae_kernels::Flux2KleinVaeKernels;
use super::{Flux2KleinChannelLastConv2d, Flux2KleinGroupNorm, Flux2KleinVaeError};

pub(super) struct Flux2KleinVaeLayerLoader<'a> {
    runtime: &'a MlxRuntime,
    vae_store: &'a Flux2KleinTensorStore,
    kernels: Rc<Flux2KleinVaeKernels>,
}

impl<'a> Flux2KleinVaeLayerLoader<'a> {
    pub(super) const fn new(
        runtime: &'a MlxRuntime,
        vae_store: &'a Flux2KleinTensorStore,
        kernels: Rc<Flux2KleinVaeKernels>,
    ) -> Self {
        Self {
            runtime,
            vae_store,
            kernels,
        }
    }
}

impl VaeLayerLoader for Flux2KleinVaeLayerLoader<'_> {
    type Norm = Flux2KleinGroupNorm;
    type Error = Flux2KleinVaeError;

    fn load_norm(&self, prefix: &str, channels: usize) -> Result<Self::Norm, Self::Error> {
        Flux2KleinGroupNorm::load(
            self.runtime,
            self.vae_store,
            Rc::clone(&self.kernels),
            prefix,
            channels,
        )
    }

    fn load_conv(
        &self,
        prefix: &str,
        input_channels: usize,
        output_channels: usize,
        kernel_edge: usize,
        padding: i32,
    ) -> Result<ChannelLastConv2d, Self::Error> {
        Flux2KleinChannelLastConv2d::load(
            self.runtime,
            self.vae_store,
            prefix,
            input_channels,
            output_channels,
            kernel_edge,
            padding,
        )
        .map(Flux2KleinChannelLastConv2d::into_inner)
    }
}

#[derive(Debug)]
pub(super) struct Flux2KleinVaeResnetBlock(VaeResnetBlock<Flux2KleinGroupNorm>);

impl Flux2KleinVaeResnetBlock {
    pub(super) fn load(
        runtime: &MlxRuntime,
        vae_store: &Flux2KleinTensorStore,
        kernels: Rc<Flux2KleinVaeKernels>,
        prefix: &str,
        input_channels: usize,
        output_channels: usize,
    ) -> Result<Self, Flux2KleinVaeError> {
        let loader = Flux2KleinVaeLayerLoader::new(runtime, vae_store, kernels);
        Ok(Self(VaeResnetBlock::load(
            &loader,
            prefix,
            input_channels,
            output_channels,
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
