//! Multi-token prediction and draft-tree target verification for the Qwen3.5 text model.

pub mod draft_round_costs;
pub mod draft_tap_capture;
#[cfg(feature = "direct-mlx")]
pub mod drafted_rows_verification;
pub(in crate::qwen3_5_text::model) mod flash_next_mtp_head;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod flash_next_tree_verification;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_text::model) mod gpu_keyed_verification;
pub mod mtp_drafting;
pub mod mtp_head;
pub(in crate::qwen3_5_text::model) mod mtp_token_picks;
pub(in crate::qwen3_5_text::model) mod tree_verification_forward;
