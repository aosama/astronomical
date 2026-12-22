//! Memory governance, working-buffer probes, and wired-ceiling accounting for Qwen3.5.

pub(in crate::qwen3_5_text::model) mod capacity_reporting;
#[cfg(feature = "direct-mlx")]
pub mod dense_layer_mlx_working_buffer_probe;
#[cfg(feature = "direct-mlx")]
pub mod expert_layer_mlx_working_buffer_probe;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod governed_leases;
#[cfg(feature = "direct-mlx")]
pub mod layer_probe_shape;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod live_memory_limit;
pub mod memory_governance;
pub(in crate::qwen3_5_text::model) mod memory_governance_helpers;
pub(in crate::qwen3_5_text::model) mod mlx_buffer_cache_bound;
pub(in crate::qwen3_5_text::model) mod model_memory_shape;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod resident_layer_accounting;
pub(in crate::qwen3_5_text::model) mod system_wired_governance;
