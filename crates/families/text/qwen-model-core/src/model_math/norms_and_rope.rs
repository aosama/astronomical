//! Fused RMSNorm, rotary position embeddings, and gated output kernels.

#[cfg(feature = "direct-mlx")]
pub mod fused_norm_rope_and_gate;
#[cfg(feature = "direct-mlx")]
pub mod fused_qkv_norm_rope_dispatch;
#[cfg(feature = "direct-mlx")]
pub mod mixer_out_channel_major_kernels;
