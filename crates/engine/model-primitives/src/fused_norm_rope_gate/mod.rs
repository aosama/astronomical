//! Fused RMSNorm, rotary position embeddings, and gated output Metal kernels.

#[cfg(feature = "direct-mlx")]
pub mod fused_norm_rope_and_gate;
#[cfg(feature = "direct-mlx")]
pub mod fused_qkv_norm_rope_dispatch;
#[cfg(feature = "direct-mlx")]
mod rms_norm_gated_output_validation;

#[cfg(feature = "direct-mlx")]
pub use fused_norm_rope_and_gate::FusedNormRopeAndGateKernels;
#[cfg(feature = "direct-mlx")]
pub use fused_qkv_norm_rope_dispatch::{
    FusedQkvGateLayout, FusedQkvNormRopeGateOutput, FusedQkvNormRopeRequest,
};
#[cfg(feature = "direct-mlx")]
pub use rms_norm_gated_output_validation::{
    ValidatedRmsNormGatedOutputGeometry, validate_rms_norm_gated_output_inputs,
};
