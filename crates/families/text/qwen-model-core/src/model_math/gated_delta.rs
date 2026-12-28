//! Gated-delta linear-attention recurrence, prework, chunkwise NAX, and tree kernels.

#[cfg(feature = "direct-mlx")]
pub mod differentiable_gated_delta;
#[cfg(feature = "direct-mlx")]
pub mod gated_delta_boundary_checkpoints;
#[cfg(all(test, feature = "direct-mlx"))]
pub(in crate::model_math) mod gated_delta_boundary_checkpoints_tests;
#[cfg(feature = "direct-mlx")]
pub mod gated_delta_chunkwise_nax;
#[cfg(feature = "direct-mlx")]
pub(in crate::model_math) mod gated_delta_chunkwise_nax_checkpoints;
#[cfg(feature = "direct-mlx")]
pub mod gated_delta_chunkwise_nax_proof;
#[cfg(feature = "direct-mlx")]
pub mod gated_delta_input_rules;
#[cfg(feature = "direct-mlx")]
pub mod gated_delta_inputs;
#[cfg(feature = "direct-mlx")]
pub mod gated_delta_launch_geometry;
#[cfg(feature = "direct-mlx")]
pub mod gated_delta_sequence;
#[cfg(feature = "direct-mlx")]
pub mod gated_delta_sequence_contract;
#[cfg(all(test, feature = "direct-mlx"))]
pub(in crate::model_math) mod gated_delta_sequence_ops_fallback_tests;
#[cfg(feature = "direct-mlx")]
pub mod gated_delta_step;
#[cfg(all(test, feature = "direct-mlx"))]
pub(in crate::model_math) mod gated_delta_test_inputs;
#[cfg(feature = "direct-mlx")]
pub mod gated_delta_tree;
#[cfg(feature = "direct-mlx")]
pub mod gated_delta_tree_commit_policy;
#[cfg(all(test, feature = "direct-mlx"))]
pub(in crate::model_math) mod gated_delta_tree_tests;
#[cfg(feature = "direct-mlx")]
pub mod gdn_decode_prework_kernel;
#[cfg(feature = "direct-mlx")]
pub mod gdn_tree_prework_kernel;
