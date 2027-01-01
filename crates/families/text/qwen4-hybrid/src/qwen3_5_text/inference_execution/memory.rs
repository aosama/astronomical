//! Forward memory accounting, live ceiling updates, and warm-slot budgets.

pub(in crate::qwen3_5_text::inference_execution) mod completed_forward_memory;
pub(in crate::qwen3_5_text) mod forward_memory_baseline;
pub(in crate::qwen3_5_text::inference_execution) mod memory_limit;
pub(in crate::qwen3_5_text::inference_execution) mod per_layer_warm_slot_budget;
