//! Gated-delta linear-attention recurrence, prework, chunkwise NAX, and tree kernels.

pub mod differentiable_gated_delta;
pub mod gated_delta_boundary_checkpoints;
#[cfg(test)]
pub(crate) mod gated_delta_boundary_checkpoints_tests;
pub mod gated_delta_chunkwise_nax;
pub(crate) mod gated_delta_chunkwise_nax_checkpoints;
pub mod gated_delta_chunkwise_nax_proof;
pub mod gated_delta_input_rules;
pub mod gated_delta_inputs;
pub mod gated_delta_launch_geometry;
pub mod gated_delta_sequence;
pub mod gated_delta_sequence_contract;
#[cfg(test)]
pub(crate) mod gated_delta_sequence_ops_fallback_tests;
pub mod gated_delta_step;
#[cfg(test)]
pub(crate) mod gated_delta_test_inputs;
pub mod gated_delta_tree;
pub mod gated_delta_tree_commit_policy;
#[cfg(test)]
pub(crate) mod gated_delta_tree_tests;
pub mod gdn_decode_prework_kernel;
pub mod gdn_tree_prework_kernel;

pub use gated_delta_inputs::{GatedDeltaInputs, PendingGatedDeltaRankACommit};
