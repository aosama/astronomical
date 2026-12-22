//! Decoding a reply in drafted rounds, used by the text engine.
//!
//! When a DFlash drafter of either generation that pairs with the target is
//! installed beside it (`engine_core::speculative_decoding::drafter_discovery`),
//! an engine hosts it (`engine_draft_runtime`) and admits the sessions whose
//! semantics drafting preserves (`speculation_session_admission`). An
//! admitted session decodes in rounds (`draft_tree_round`): the drafter
//! proposes a tree of continuations, the target verifies all of it in one
//! pass and keeps the chain its own picks follow.
//!
//! Everything here is written against `DraftRoundTarget`, so the
//! target decides only how a verified tree's pass is evaluated and how it is
//! made ready.

pub mod draft_model_status_report;
pub mod draft_round_target;
pub mod draft_tree_round;
mod draft_tree_round_selection;
pub mod draft_tree_size;
mod drafter_target_rows;
pub mod engine_draft_runtime;
pub mod sequential_constrained_verification;
mod shortlist_candidates;
pub mod speculation_session_admission;

#[cfg(test)]
mod draft_tree_round_tests;
#[cfg(test)]
mod draft_tree_size_tests;
#[cfg(test)]
mod sequential_constrained_verification_tests;
#[cfg(test)]
mod speculation_session_admission_tests;
