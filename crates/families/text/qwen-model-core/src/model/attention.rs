//! Full-attention projections, validation, exact one-row attention, and output gates.

#[cfg(feature = "direct-mlx")]
pub mod attention_in_engine;
#[cfg(feature = "direct-mlx")]
pub mod decoder_layer_attention;
#[cfg(feature = "direct-mlx")]
pub mod differentiable_attention;
#[cfg(feature = "direct-mlx")]
pub mod full_attention;
#[cfg(feature = "direct-mlx")]
pub(in crate::model) mod full_attention_projection;
#[cfg(feature = "direct-mlx")]
pub(in crate::model) mod full_attention_validation;
#[cfg(feature = "direct-mlx")]
pub mod mixer_out_engine;
#[cfg(feature = "direct-mlx")]
pub mod one_row_exact_attention;
#[cfg(feature = "direct-mlx")]
pub mod output_gate_engine;
#[cfg(feature = "direct-mlx")]
pub mod shared_expert_engine;
