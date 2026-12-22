//! Decode-step and in-graph expert table serving for the Qwen3.5 text model.

#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod in_graph_lookup_admission;
// The one module of in-graph serving with unsafe code: its host step
// reaches the model from MLX's thread. The module says why that is sound.
#[cfg(feature = "direct-mlx")]
#[allow(unsafe_code)]
pub(in crate::qwen3_5_text::model) mod in_graph_route_lookup;
pub(in crate::qwen3_5_text::model) mod in_graph_serving_record;
#[cfg(feature = "direct-mlx")]
pub mod in_graph_table_serving;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod mixed_decode_execution;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod optimistic_table_serving;
pub(in crate::qwen3_5_text::model) mod reply_forward_memory_redo;
pub mod reply_stage_tally;
#[cfg(feature = "direct-mlx")]
pub mod routed_reply_recording;
