//! Streamed expert paging, residency, and route dispatch for the Qwen3.5 text model.

#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod astro_expert_cache_plus_streamed_page_route;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod deferred_expert_demand;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod diagnostic_paging;
pub mod direct_expert_fetch;
pub mod direct_expert_fetch_tally;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod expert_memory_mode;
#[cfg(feature = "direct-mlx")]
pub mod expert_reuse;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod expert_reuse_union_offer;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod expert_storage_streaming;
pub(in crate::qwen3_5_text::model) mod expert_streaming_stats;
pub(in crate::qwen3_5_text::model) mod miss_route_dispatch;
pub(in crate::qwen3_5_text::model) mod paged_execution;
pub(in crate::qwen3_5_text::model) mod paged_execution_guards;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod paged_execution_mode;
#[cfg(all(test, feature = "direct-mlx"))]
pub(in crate::qwen3_5_text::model) mod paged_execution_tests;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod paged_route_resolution;
pub(in crate::qwen3_5_text::model) mod paged_shared_expert_combination;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text) mod phase_aware_expert_residency;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod read_through_residency;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod request_expert_storage_read_tally;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod route_id_materialization;
#[cfg(feature = "direct-mlx")]
pub mod route_observation;
pub(in crate::qwen3_5_text::model) mod routed_layer_input;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod seat_planned_complete_layers;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod streamed_expert_assignment_steps;
