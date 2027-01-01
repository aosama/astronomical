//! Speculative decoding: a small drafter proposes several tokens, and the
//! target checks them all in one pass and keeps the ones it would have
//! written itself.
//!
//! This module is family-neutral. A target lends the drafter its embedding
//! rows, output head and tapped hidden rows; nothing here knows which model
//! family that is.

pub mod context_copy;
pub mod dflash_drafter;
pub mod draft_policy;
mod draft_policy_context_copy;
mod draft_policy_priors;
pub mod drafter_discovery;
pub mod edit_realignment;
pub mod keyed_sampling;
pub mod numeric_progression;
pub mod shadow_automaton;
mod shadow_cues;
pub mod suffix_index;
pub mod tree_rows;
pub mod unused_drafter_status;
pub mod verification_decision;

#[cfg(test)]
mod drafter_discovery_tests;
