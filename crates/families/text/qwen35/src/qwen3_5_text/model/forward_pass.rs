//! Forward-pass execution, layer submission, and readout for the Qwen3.5 text model.

#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod custom_metal_kernels_in_use;
#[cfg(feature = "direct-mlx")]
pub mod decision_readout;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod decoder_layer_forward;
pub mod decoder_stack_suffix_forward;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod evaluation;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod forward;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod forward_attribution;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod forward_attribution_generation;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod forward_graph;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod forward_layer_weights;
pub(in crate::qwen3_5_text::model) mod lane_mixing_decoder_layer;
#[cfg(feature = "direct-mlx")]
pub mod layer_submission;
pub mod streaming_model;
