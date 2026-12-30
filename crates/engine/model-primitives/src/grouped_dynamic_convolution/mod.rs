//! Fused grouped dynamic causal convolution primitive for DFlash2 drafter
//! sublayers (issue #2656).

pub mod grouped_dynamic_convolution_kernel;
#[cfg(test)]
mod grouped_dynamic_convolution_tests;

pub use grouped_dynamic_convolution_kernel::{
    DFlashConvResidualRmsNormInputs, DFlashConvResidualRmsNormOutput,
    GroupedDynamicConvolutionInputs, GroupedDynamicConvolutionKernel,
    dflash_conv_residual_rms_norm, dflash_conv_residual_rms_norm_accepts,
    grouped_dynamic_convolution, grouped_dynamic_convolution_accepts,
};
