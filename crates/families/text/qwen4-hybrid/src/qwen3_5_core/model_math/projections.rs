//! Dense projections, sibling fusion, and forward tensor contracts.

#[cfg(feature = "direct-mlx")]
pub mod dense_projection;
#[cfg(feature = "direct-mlx")]
pub mod forward_contract;
#[cfg(feature = "direct-mlx")]
mod full_attention_qkv_fusion;
#[cfg(feature = "direct-mlx")]
pub mod fused_projections;
#[cfg(feature = "direct-mlx")]
pub mod tensor_slicing;
