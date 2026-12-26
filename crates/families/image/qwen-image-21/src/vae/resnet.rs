//! Qwen-Image-2.1 decoder residual block plugged into the shared
//! [`VaeResnetBlock`] with fused Metal `L2-RMSNorm + SiLU` (#3536).

use std::rc::Rc;

use image_generation::mlx_vae_primitives::{ChannelLastConv2d, VaeLayerLoader, VaeResnetBlock};
use runtime_integration::{MlxRuntime, MlxSafetensors};

use super::QwenImage21VaeError;
use super::convolution::QwenImage21VaeSpatialConv;
use super::fused_vae_kernels::QwenImage21VaeKernels;
use super::rms_norm::QwenImage21VaeRmsNorm;

pub(super) type QwenImage21VaeResnetBlock = VaeResnetBlock<QwenImage21VaeRmsNorm>;

pub(super) struct QwenImage21VaeLayerLoader<'a> {
    runtime: &'a MlxRuntime,
    tensors: &'a MlxSafetensors,
    kernels: Rc<QwenImage21VaeKernels>,
}

impl<'a> QwenImage21VaeLayerLoader<'a> {
    pub(super) const fn new(
        runtime: &'a MlxRuntime,
        tensors: &'a MlxSafetensors,
        kernels: Rc<QwenImage21VaeKernels>,
    ) -> Self {
        Self {
            runtime,
            tensors,
            kernels,
        }
    }

    #[must_use]
    pub(super) fn kernels(&self) -> Rc<QwenImage21VaeKernels> {
        Rc::clone(&self.kernels)
    }

    #[must_use]
    pub(super) const fn runtime(&self) -> &'a MlxRuntime {
        self.runtime
    }

    #[must_use]
    pub(super) const fn tensors(&self) -> &'a MlxSafetensors {
        self.tensors
    }
}

impl VaeLayerLoader for QwenImage21VaeLayerLoader<'_> {
    type Norm = QwenImage21VaeRmsNorm;
    type Error = QwenImage21VaeError;

    fn load_norm(&self, prefix: &str, channels: usize) -> Result<Self::Norm, Self::Error> {
        QwenImage21VaeRmsNorm::load(self.runtime, self.tensors, self.kernels(), prefix, channels)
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
            self.runtime,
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
