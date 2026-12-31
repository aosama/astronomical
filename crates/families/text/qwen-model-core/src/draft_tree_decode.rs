//! Decoding a reply in drafted rounds, re-exported from
//! `text_generation::speculative` with Qwen 3.5 / Qwen 4 target adapters.
//!
//! Family-agnostic round execution, shortlist scoring, sequential constrained
//! verification, drafter loading, status reporting, tree sizing, and session
//! admission live in `text_generation::speculative`. This module keeps the
//! `DraftRoundTarget` trait and thin Qwen adapters so existing callers compile
//! unchanged.

pub mod draft_model_status_report;
pub mod draft_round_target;
pub mod draft_tree_round;
pub mod draft_tree_size;
mod drafter_target_rows;
pub mod engine_draft_runtime;
pub mod sequential_constrained_verification;
mod shortlist_candidates;
pub mod speculation_session_admission;
