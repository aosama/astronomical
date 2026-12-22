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
mod context_copy_tests;
#[cfg(test)]
mod draft_policy_tests;
#[cfg(test)]
mod drafter_discovery_tests;
#[cfg(test)]
mod edit_realignment_tests;
#[cfg(test)]
mod keyed_sampling_tests;
#[cfg(test)]
mod numeric_progression_tests;
#[cfg(test)]
mod shadow_automaton_tests;
#[cfg(test)]
mod suffix_index_tests;
#[cfg(test)]
mod tree_rows_tests;
#[cfg(test)]
mod verification_decision_tests;
