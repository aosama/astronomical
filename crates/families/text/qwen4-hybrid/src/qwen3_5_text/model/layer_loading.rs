//! Artifact binding and sparse expert layer loading for the Qwen3.5 MoE / Qwen4 backbone.

#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod artifact_loading;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod streaming_expert_runtime_loading;
pub(in crate::qwen3_5_text::model) mod whole_model_holding;
