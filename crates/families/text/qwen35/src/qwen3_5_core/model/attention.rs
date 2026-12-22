//! Full-attention projections, validation, exact one-row attention, and output gates.

#[cfg(feature = "direct-mlx")]
pub mod decoder_layer_attention;
#[cfg(feature = "direct-mlx")]
pub mod differentiable_attention;
#[cfg(feature = "direct-mlx")]
pub mod full_attention;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_core::model) mod full_attention_projection;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_core::model) mod full_attention_validation;
#[cfg(feature = "direct-mlx")]
pub mod one_row_exact_attention;
#[cfg(feature = "direct-mlx")]
pub mod output_gate_engine;
