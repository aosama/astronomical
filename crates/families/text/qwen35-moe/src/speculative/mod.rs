//! Speculative decoding for `qwen35-moe`: DFlash2 draft-tree verification
//! and clean 1-lane in-checkpoint MoE MTP head drafting.

pub mod mtp_head;
pub mod shortlist;
pub mod tree_forward;

pub use mtp_head::MoeMtpHeadOutput;
pub use tree_forward::{MoeDraftTreeVerification, MoeTreeLayerRows};
