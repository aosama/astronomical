//! Journeys over a real folded ternary pack (Prism ML's Ternary Bonsai) on the
//! shared Qwen 3.5 core, which serves these packs since #2595:
//!
//! - `shared_core_validation`: the core validates the pack.
//! - `decoder_state_dtypes`: decoder state is saved in the precision the
//!   forward produces.
//! - `prefill_chunk_breakdown`: where a prompt chunk's GPU time goes, by
//!   kernel and between layers (any Qwen 3.5 core pack).
//! - `shared_core_reply_token_profile`: where one reply token's time goes.
//! - `stacked_sibling_projection_verdict`: stacked sibling matmuls against
//!   one launch each.
//! - `elementwise_fusion_parity`: fused elementwise kernels against MLX.
//! - `qwen4_profiling_baseline`, `qwen4_mtp_payoff`, `qwen4_dflash2_payoff`:
//!   Qwen 4 / Flash-Next roofline, MTP, and branching DFlash2 payoff journeys
//!   (`cargo measure qwen4-*`).
//!
//! Every journey loads the real pack, touches the graphics processor, and is
//! therefore `#[serial]` and `#[ignore]`d; name the pack with `model_directory`
//! in the explicit test-run configuration.

pub(crate) mod support;

mod decoder_state_dtypes;
mod elementwise_fusion_parity;
mod prefill_chunk_breakdown;
mod qwen4_dflash2_payoff;
mod qwen4_mtp_payoff;
mod qwen4_profiling_baseline;
mod qwen4_profiling_context;
mod qwen4_work_declarations;
mod qwen4_zero_weight_dflash2_aba;
mod served_chunk_sorted_expert_verdict;
mod shared_core;
mod shared_core_reply_token_profile;
mod shared_core_validation;
mod stacked_sibling_projection_verdict;

pub(crate) use shared_core::{loaded_shared_core, shared_core_greedy_tokens};
