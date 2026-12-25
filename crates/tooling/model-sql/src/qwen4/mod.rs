//! Qwen 4 (`qwen4_exp` / `qwen4_moe`) implementation of [`ModelDatabaseBackend`].

pub mod database_backend;
pub mod schema_inspector;
mod schema_inspector_tables;
mod schema_runtime_tables;

#[cfg(test)]
mod schema_inspector_tests;

#[cfg(feature = "direct-mlx")]
pub mod explain_executor;
#[cfg(feature = "direct-mlx")]
mod explain_layer_steps;
#[cfg(feature = "direct-mlx")]
pub mod explain_metrics;
#[cfg(all(test, feature = "direct-mlx"))]
mod explain_metrics_tests;
#[cfg(feature = "direct-mlx")]
mod forward_helpers;
#[cfg(feature = "direct-mlx")]
mod patch_calibration;
#[cfg(feature = "direct-mlx")]
pub mod patch_executor;
#[cfg(feature = "direct-mlx")]
pub mod patch_verifier;
#[cfg(feature = "direct-mlx")]
mod select_helpers;

pub use database_backend::Qwen4DatabaseBackend;
