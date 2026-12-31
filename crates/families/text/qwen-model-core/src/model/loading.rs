//! Model base type, weight loading pipeline, embedding row reads, and telemetry.

#[cfg(feature = "direct-mlx")]
pub mod base;
#[cfg(feature = "direct-mlx")]
pub mod bound_weight_dtype_flow;
#[cfg(feature = "direct-mlx")]
pub mod disk_embedding_rows;
#[cfg(all(test, feature = "direct-mlx"))]
mod disk_embedding_rows_tests;
#[cfg(feature = "direct-mlx")]
pub mod embedding_row_reads;
#[cfg(all(test, feature = "direct-mlx"))]
mod embedding_row_reads_tests;
#[cfg(feature = "direct-mlx")]
pub mod flash_next_dispatch;
#[cfg(feature = "direct-mlx")]
pub mod layer_additions;
#[cfg(feature = "direct-mlx")]
pub mod live_memory_observation;
#[cfg(all(test, feature = "direct-mlx"))]
mod live_memory_observation_tests;
#[cfg(feature = "direct-mlx")]
pub mod loading_geometry;
#[cfg(feature = "direct-mlx")]
pub mod loading_pipeline;
#[cfg(feature = "direct-mlx")]
pub mod mlx_layout_projection;
#[cfg(feature = "direct-mlx")]
pub mod optional_accelerators;
#[cfg(feature = "direct-mlx")]
pub mod probe_token_ids;
#[cfg(feature = "direct-mlx")]
pub mod register_ordered_projections;
#[cfg(feature = "direct-mlx")]
pub mod serving_model;
#[cfg(feature = "direct-mlx")]
pub mod shared_model_methods;
