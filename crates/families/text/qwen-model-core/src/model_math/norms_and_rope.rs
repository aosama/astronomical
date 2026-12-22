//! Fused RMSNorm, rotary position embeddings, and gated output kernels.

#[cfg(feature = "direct-mlx")]
pub mod fused_norm_rope_and_gate;
