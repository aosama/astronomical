//! Mixture-of-experts routing, fused decode kernels, and expert output combination.

#[cfg(feature = "direct-mlx")]
pub mod feed_forward_weights;
#[cfg(feature = "direct-mlx")]
pub mod fused_moe_decode;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_core::model_math) mod fused_moe_decode_plan;
#[cfg(feature = "direct-mlx")]
pub mod fused_moe_decode_proof;
#[cfg(feature = "direct-mlx")]
pub mod output_combination;
#[cfg(feature = "direct-mlx")]
pub mod routing;
#[cfg(feature = "direct-mlx")]
pub mod sorted_expert_shared_combination;
#[cfg(all(test, feature = "direct-mlx"))]
pub(in crate::qwen3_5_core::model_math) mod sorted_expert_shared_combination_tests;
