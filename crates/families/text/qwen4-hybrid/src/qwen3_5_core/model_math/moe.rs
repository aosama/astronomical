//! Mixture-of-experts weight bindings plus re-exports and thin Qwen 3.5
//! adapters over `model_primitives::moe_decode_gemv`.

#[cfg(feature = "direct-mlx")]
pub mod feed_forward_weights;
#[cfg(feature = "direct-mlx")]
pub mod fused_moe_decode;
#[cfg(feature = "direct-mlx")]
pub mod fused_moe_decode_proof;
#[cfg(feature = "direct-mlx")]
pub mod output_combination;
#[cfg(feature = "direct-mlx")]
pub mod routing;
#[cfg(feature = "direct-mlx")]
pub mod sorted_expert_shared_combination;
