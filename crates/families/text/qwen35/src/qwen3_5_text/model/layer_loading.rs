//! Artifact binding and dense/sparse layer loading for the Qwen3.5 text model.

#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod artifact_loading;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod dense_layer_counts;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod dense_layer_measurement;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod dense_layer_payload;
#[cfg(feature = "direct-mlx")]
pub mod dense_layer_reads;
#[cfg(all(test, feature = "direct-mlx"))]
pub(in crate::qwen3_5_text::model) mod dense_layer_reads_tests;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod dense_layer_register_order;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod dense_layer_residency;
#[cfg(feature = "direct-mlx")]
pub mod dense_layer_streamer;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod dense_streaming_loading;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod streaming_expert_runtime_loading;
pub(in crate::qwen3_5_text::model) mod whole_model_holding;
