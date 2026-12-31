//! Re-exports of family-neutral Gated DeltaNet primitives from `model-primitives`,
//! plus thin Qwen 3.5 adapter wrappers for config- and `TextExecutionError`-typed callers.

#[cfg(feature = "direct-mlx")]
pub mod gated_delta_step;
#[cfg(feature = "direct-mlx")]
pub mod gated_delta_tree_commit_policy;

#[cfg(feature = "direct-mlx")]
pub use model_primitives::gated_delta::{
    differentiable_gated_delta, gated_delta_boundary_checkpoints, gated_delta_chunkwise_nax,
    gated_delta_chunkwise_nax_proof, gated_delta_input_rules, gated_delta_inputs,
    gated_delta_launch_geometry, gated_delta_sequence, gated_delta_sequence_contract,
    gated_delta_tree, gdn_decode_prework_kernel, gdn_tree_prework_kernel,
};
