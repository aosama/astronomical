#[cfg(feature = "direct-mlx")]
pub mod mlp;
#[cfg(feature = "direct-mlx")]
pub mod mtp_head_weights;
pub use qwen_core::artifacts::dense_tensor_spec as tensor_spec;
