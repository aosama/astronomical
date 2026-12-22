//! Quantized key/value cache packing, rotation, and attention kernels.

#[cfg(feature = "direct-mlx")]
pub mod quantized_kv_attention;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_core::model_math) mod quantized_kv_attention_launch;
