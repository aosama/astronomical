//! Family-agnostic speculative decoding shell shared across text model families
//! (issue #3728).
//!
//! Pure admission, tree-sizing, payoff, adaptive MTP depth, context-copy
//! policy, and reply-drafting accounting modules compile unconditionally so
//! they remain unit-testable without a GPU. The round execution driver,
//! shortlist scoring, sequential constrained verification, and drafter runtime
//! loader sit behind `direct-mlx` and operate against [`draft_round_target::DraftRoundModel`].

pub mod adaptive_mtp_depth;
pub mod context_copy_proposer;
pub mod draft_round_payoff;
pub mod draft_tree_size;
pub mod draft_vocabulary;
pub mod hosted_drafter_bytes;
pub mod reply_drafting_record;
pub mod speculation_session_admission;

#[cfg(feature = "direct-mlx")]
pub mod draft_model_status_report;
#[cfg(feature = "direct-mlx")]
pub mod draft_policy_runtime;
#[cfg(feature = "direct-mlx")]
pub mod draft_round_target;
#[cfg(feature = "direct-mlx")]
pub mod draft_session;
#[cfg(feature = "direct-mlx")]
pub mod draft_tree_round;
#[cfg(feature = "direct-mlx")]
mod draft_tree_round_selection;
#[cfg(feature = "direct-mlx")]
pub mod drafter_target_rows;
#[cfg(feature = "direct-mlx")]
pub mod engine_draft_runtime;
#[cfg(feature = "direct-mlx")]
pub mod gpu_keyed_verification;
#[cfg(feature = "direct-mlx")]
mod host_logit_sampling;
#[cfg(feature = "direct-mlx")]
pub mod hybrid_tree;
#[cfg(feature = "direct-mlx")]
pub mod hybrid_tree_macros;
#[cfg(feature = "direct-mlx")]
pub mod sequential_constrained_verification;
#[cfg(feature = "direct-mlx")]
pub mod shortlist_candidates;
#[cfg(feature = "direct-mlx")]
pub mod speculative_decode_driver;
#[cfg(feature = "direct-mlx")]
pub mod speculative_prompt_taps;

#[cfg(all(test, feature = "direct-mlx"))]
mod draft_tree_round_tests;
#[cfg(test)]
mod draft_tree_size_tests;
#[cfg(all(test, feature = "direct-mlx"))]
mod sequential_constrained_verification_tests;
#[cfg(test)]
mod speculation_session_admission_tests;
