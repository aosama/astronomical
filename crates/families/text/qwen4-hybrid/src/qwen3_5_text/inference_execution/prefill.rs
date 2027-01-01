//! Layer-at-a-time prompt prefill, span planning, cache capture, and recovery.

pub(in crate::qwen3_5_text::inference_execution) mod astro_ssd_prompt_cache_capture_engine;
pub(in crate::qwen3_5_text::inference_execution) mod layer_at_a_time_prefill;
pub use crate::qwen3_5_text::model::layer_major_span_plan;
pub(in crate::qwen3_5_text::inference_execution) mod neural_engine_prompt_spans;
pub(in crate::qwen3_5_text::inference_execution) mod prefill_advance;
pub(in crate::qwen3_5_text::inference_execution) mod prefill_chunk_planning;
pub(in crate::qwen3_5_text::inference_execution) mod prefill_memory_recovery;
pub(in crate::qwen3_5_text::inference_execution) mod prompt_prefill_errors;
