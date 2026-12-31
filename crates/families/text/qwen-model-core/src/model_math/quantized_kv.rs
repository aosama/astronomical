//! Re-exports of family-neutral quantized key/value packing, rotation, and
//! attention kernels from `model-primitives`.

#[cfg(feature = "direct-mlx")]
pub use model_primitives::quantized_kv_attention::quantized_kv_kernels as quantized_kv_attention;
