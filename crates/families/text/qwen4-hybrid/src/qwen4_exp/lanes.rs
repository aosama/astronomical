//! Flash-Next (`qwen4_exp`) multi-lane hyper-connection norms, lane mixing,
//! and fused decode kernels.

#[cfg(feature = "direct-mlx")]
pub mod centered_norm;
#[cfg(feature = "direct-mlx")]
pub mod hc_decode_kernels;
#[cfg(feature = "direct-mlx")]
pub(super) mod hc_decode_nax_kernels;
#[cfg(feature = "direct-mlx")]
pub(super) mod hc_decode_plan;
#[cfg(feature = "direct-mlx")]
pub mod hc_decode_proof;
#[cfg(feature = "direct-mlx")]
pub mod hyper_connection;
#[cfg(feature = "direct-mlx")]
pub(super) mod hyper_connection_composed;
#[cfg(feature = "direct-mlx")]
pub mod lane_mixing_kernels;
#[cfg(feature = "direct-mlx")]
mod lane_mixing_kernels_helpers;
#[cfg(feature = "direct-mlx")]
pub mod lane_mixing_proof;
