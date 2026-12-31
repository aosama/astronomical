//! Re-exports of family-neutral RMSNorm+RoPE+gate primitives from
//! `model-primitives`, paired with Qwen4's ANE channel-major Mixer OUT kernels.

#[cfg(feature = "direct-mlx")]
pub mod fused_norm_rope_and_gate;
#[cfg(feature = "direct-mlx")]
pub mod mixer_out_channel_major_kernels;
