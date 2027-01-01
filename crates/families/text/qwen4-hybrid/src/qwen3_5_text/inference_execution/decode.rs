//! Autoregressive decode step, prefill-to-decode handoffs, and finalization.

pub(in crate::qwen3_5_text::inference_execution) mod advance_generation;
pub(in crate::qwen3_5_text::inference_execution) mod decode_expert_memory_handoff;
pub(in crate::qwen3_5_text::inference_execution) mod decode_whole_layer_keep;
pub(in crate::qwen3_5_text::inference_execution) mod decoder_state_reuse;
pub(in crate::qwen3_5_text::inference_execution) mod generation_finalization;
pub(in crate::qwen3_5_text::inference_execution) mod inject_input_tokens;
pub(in crate::qwen3_5_text::inference_execution) mod sparse_kv_offload_handoff;
