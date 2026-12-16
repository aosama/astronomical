mod adaptive_mtp_depth;
mod advance_generation;
mod astro_ssd_prompt_cache_capture_engine;
mod completed_forward_memory;
mod context_copy_proposer;
/// Prefill-to-decode no-I/O reconciliation: lift pressure and preserve topology.
mod decode_expert_memory_handoff;
/// How many layers a reply keeps whole, and giving up the rest.
mod decode_whole_layer_keep;
mod decoder_state_reuse;
mod draft_policy_runtime;
mod draft_round_payoff;
mod draft_tree_reply_drafting;
mod engine_construction;
pub mod engine_request;
mod engine_state;
pub(in crate::qwen3_5_text) mod forward_memory_baseline;
mod generation_finalization;
mod hosted_drafter_bytes;
mod inference_execution_bridge;
mod inject_input_tokens;
mod layer_at_a_time_prefill;
pub mod layer_major_span_plan;
mod memory_limit;
mod model_loading;
mod model_loading_finalization;
mod mtp_reply_drafting;
mod neural_engine_prompt_spans;
mod per_layer_warm_slot_budget;
mod prefill_advance;
mod prefill_chunk_planning;
mod prefill_memory_recovery;
mod prompt_prefill_errors;
mod reply_drafting_record;
mod sparse_kv_offload_handoff;
mod start_generation;
mod test_controls;
pub use test_controls::Qwen3_5TextEngineTestControls;

use crate::MlxInferenceEngine;

// Kept so the phase files keep resolving the model as `super::Qwen3_5Model`
// after the state and constructors moved into their own files.
use super::model::Qwen3_5Model;

pub use engine_construction::TextEngineSettings;
pub use engine_state::{Qwen3_5EngineState, Qwen3_5InferenceExecution};
pub use memory_limit::safe_minimum_mlx_memory_ceiling_bytes;

/// Qwen3.5 inference engine backed by the architecture-neutral MLX owner driver.
pub type Qwen3_5TextEngine = MlxInferenceEngine<Qwen3_5InferenceExecution>;

pub use text_generation::engine_errors::{fatal_engine_error, fatal_runtime_error};
