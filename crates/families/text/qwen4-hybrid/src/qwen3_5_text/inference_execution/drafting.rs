//! Speculative drafting policy, MTP/draft-tree execution, and payoff accounting.

pub(in crate::qwen3_5_text::inference_execution) mod adaptive_mtp_depth;
pub(in crate::qwen3_5_text::inference_execution) mod context_copy_proposer;
pub(in crate::qwen3_5_text::inference_execution) mod draft_policy_runtime;
pub(in crate::qwen3_5_text::inference_execution) mod draft_round_payoff;
pub(in crate::qwen3_5_text::inference_execution) mod draft_tree_reply_drafting;
pub(in crate::qwen3_5_text::inference_execution) mod draft_tree_round_execution;
pub(in crate::qwen3_5_text::inference_execution) mod hosted_drafter_bytes;
pub(in crate::qwen3_5_text::inference_execution) mod mtp_reply_drafting;
pub(in crate::qwen3_5_text::inference_execution) mod reply_drafting_record;
