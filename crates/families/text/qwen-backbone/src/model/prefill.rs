//! Layer-major prompt prefill and layer prefetching for the Qwen3.5 text model.

// Holds one streamed layer for every span of a layer-at-a-time prompt.
pub mod held_prompt_expert_layer;
#[cfg(feature = "direct-mlx")]
pub(in crate::model) mod layer_major_checkpoint_parity;
pub(in crate::model) mod layer_major_image_parity;
#[cfg(feature = "direct-mlx")]
pub mod layer_major_prefill;
#[cfg(feature = "direct-mlx")]
pub(in crate::model) mod layer_major_prefill_run;
pub(in crate::model) mod layer_major_span_embedding;
pub mod layer_major_span_plan;
pub(in crate::model) mod layer_major_span_redo;
pub(in crate::model) mod layer_major_span_state;
pub(in crate::model) mod neural_engine_host;
// Reads the next streamed layer while the graphics processor computes.
pub mod prefill_complete_layer_prefetch;
#[cfg(test)]
pub(in crate::model) mod prefill_complete_layer_prefetch_tests;
pub(in crate::model) mod prefill_partial_layer_read;
#[cfg(test)]
pub(in crate::model) mod prefill_partial_layer_read_tests;
#[cfg(feature = "direct-mlx")]
pub(in crate::model) mod prefill_partial_page;
pub(in crate::model) mod tiled_routed_experts;
pub(in crate::model) mod token_row_gate_up;
