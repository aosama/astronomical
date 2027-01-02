//! Gated-delta linear-attention layers, convolution, and recurrence wiring.

#[cfg(feature = "direct-mlx")]
pub mod gated_delta;
#[cfg(feature = "direct-mlx")]
mod gated_delta_ane_attention_in;
#[cfg(feature = "direct-mlx")]
pub mod gated_delta_ane_prefill;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_core::model) mod gated_delta_convolution;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_core::model) mod gated_delta_recurrence;
