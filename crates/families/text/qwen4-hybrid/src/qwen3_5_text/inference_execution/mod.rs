mod decode;
mod drafting;
mod loading;
mod memory;
mod prefill;

use decode::{decode_expert_memory_handoff, decode_whole_layer_keep, sparse_kv_offload_handoff};
use drafting::{
    adaptive_mtp_depth, context_copy_proposer, draft_policy_runtime, draft_round_payoff,
    draft_tree_reply_drafting, hosted_drafter_bytes, mtp_reply_drafting, reply_drafting_record,
};
pub use loading::engine_request;
use loading::{engine_construction, engine_state, test_controls};
pub(in crate::qwen3_5_text) use memory::forward_memory_baseline;
use memory::{completed_forward_memory, memory_limit, per_layer_warm_slot_budget};
pub use prefill::layer_major_span_plan;
use prefill::{
    layer_at_a_time_prefill, prefill_chunk_planning, prefill_memory_recovery, prompt_prefill_errors,
};

pub use test_controls::Qwen3_5TextEngineTestControls;

use crate::MlxInferenceEngine;

// Kept so phase submodules resolve the model via
// `crate::qwen3_5_text::inference_execution::Qwen3_5Model`.
use super::model::Qwen3_5Model;

pub(crate) use engine_construction::StartupPromptChunkPolicy;
pub use engine_construction::TextEngineSettings;
pub use engine_state::{Qwen3_5EngineState, Qwen3_5InferenceExecution};
pub use memory_limit::safe_minimum_mlx_memory_ceiling_bytes;

/// Qwen3.5 inference engine backed by the architecture-neutral MLX owner driver.
pub type Qwen3_5TextEngine = MlxInferenceEngine<Qwen3_5InferenceExecution>;

pub use text_generation::engine_errors::{fatal_engine_error, fatal_runtime_error};
