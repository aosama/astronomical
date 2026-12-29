//! Qwen4 Layer-1 PLE N-gram entity-row planner, differentiable 40-layer `EngramEdit`
//! fact compiler, staged verify-driven coordinator, and 360-degree X-ray & ablation probe.

#![forbid(unsafe_code)]

pub mod algebraic_row_allocator;
pub mod error;
pub mod expression_generation;
pub mod row_collision_planner;
pub mod target_rows;
mod target_rows_relations;
mod target_sequences;

#[cfg(feature = "direct-mlx")]
pub mod coordinator;
#[cfg(feature = "direct-mlx")]
pub mod explorer_probe;
#[cfg(feature = "direct-mlx")]
pub mod fact_compiler;
#[cfg(feature = "direct-mlx")]
pub mod forward;
#[cfg(feature = "direct-mlx")]
pub mod inference;
#[cfg(feature = "direct-mlx")]
pub mod runtime_init;
#[cfg(feature = "direct-mlx")]
pub mod weights;

pub mod worker_entry;
