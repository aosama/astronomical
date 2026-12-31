//! Dense projections, sibling fusion, Hadamard rotations, and forward tensor contracts.

#[cfg(feature = "direct-mlx")]
pub mod dense_projection;
#[cfg(feature = "direct-mlx")]
pub mod forward_contract;
#[cfg(feature = "direct-mlx")]
mod full_attention_qkv_fusion;
#[cfg(feature = "direct-mlx")]
pub mod fused_projections;
#[cfg(feature = "direct-mlx")]
pub mod hadamard_rotation;
#[cfg(feature = "direct-mlx")]
pub mod signed_rotation_kernel;
#[cfg(feature = "direct-mlx")]
pub mod tensor_slicing;
