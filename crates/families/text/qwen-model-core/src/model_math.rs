//! Shared Qwen3.5 family model math and typed weight structures (issue #1132).
//!
//! These are the pieces every Qwen3.5 model executes:
//! the family execution error, the forward input/output contract, tensor
//! slicing helpers, typed decoder-layer weights (dense and mixture-of-experts),
//! the MoE routing and expert-output combination math, the GDN (gated delta
//! net) sequence kernels, and the shard-to-typed-weights binding. Submodules
//! are grouped by math domain (`attention`, `draft_heads`, `gated_delta`,
//! `moe`, `norms_and_rope`, `projections`, `quantized_kv`, `weight_storage`,
//! and `weights`), with each launcher's `metal/` directory co-located beside
//! it, and every module keeps its `direct-mlx` feature gate unchanged.

mod attention;
mod draft_heads;
mod gated_delta;
mod moe;
mod norms_and_rope;
mod projections;
mod quantized_kv;
mod weight_storage;
#[cfg(feature = "direct-mlx")]
pub mod weights;

#[cfg(feature = "direct-mlx")]
pub use attention::row_exact_one_row_attention;
#[cfg(feature = "direct-mlx")]
pub use attention::row_exact_tree_attention;
#[cfg(feature = "direct-mlx")]
use attention::row_exact_tree_attention_launch;
#[cfg(feature = "direct-mlx")]
pub use draft_heads::coarse_draft_lm_head;
#[cfg(feature = "direct-mlx")]
pub use draft_heads::draft_vocabulary;
#[cfg(feature = "direct-mlx")]
pub use draft_heads::moe_mtp_head_weights;
#[cfg(feature = "direct-mlx")]
pub use draft_heads::mtp_head_kind;
#[cfg(feature = "direct-mlx")]
pub use draft_heads::mtp_head_layer_weights;
#[cfg(feature = "direct-mlx")]
pub use gated_delta::differentiable_gated_delta;
#[cfg(feature = "direct-mlx")]
pub use gated_delta::gated_delta_boundary_checkpoints;
#[cfg(feature = "direct-mlx")]
pub use gated_delta::gated_delta_chunkwise_nax;
#[cfg(feature = "direct-mlx")]
pub use gated_delta::gated_delta_chunkwise_nax_proof;
#[cfg(feature = "direct-mlx")]
pub use gated_delta::gated_delta_input_rules;
#[cfg(feature = "direct-mlx")]
pub use gated_delta::gated_delta_inputs;
#[cfg(feature = "direct-mlx")]
pub use gated_delta::gated_delta_launch_geometry;
#[cfg(feature = "direct-mlx")]
pub use gated_delta::gated_delta_sequence;
#[cfg(feature = "direct-mlx")]
pub use gated_delta::gated_delta_sequence_contract;
#[cfg(feature = "direct-mlx")]
pub use gated_delta::gated_delta_step;
#[cfg(all(test, feature = "direct-mlx"))]
use gated_delta::gated_delta_test_inputs;
#[cfg(feature = "direct-mlx")]
pub use gated_delta::gated_delta_tree;
#[cfg(feature = "direct-mlx")]
pub use gated_delta::gated_delta_tree_commit_policy;
#[cfg(feature = "direct-mlx")]
pub use gated_delta::gdn_decode_prework_kernel;
#[cfg(feature = "direct-mlx")]
pub use gated_delta::gdn_tree_prework_kernel;
#[cfg(feature = "direct-mlx")]
pub use moe::feed_forward_weights;
#[cfg(feature = "direct-mlx")]
pub use moe::fused_moe_decode;
#[cfg(feature = "direct-mlx")]
use moe::fused_moe_decode_plan;
#[cfg(feature = "direct-mlx")]
pub use moe::fused_moe_decode_proof;
#[cfg(feature = "direct-mlx")]
pub use moe::output_combination;
#[cfg(feature = "direct-mlx")]
pub use moe::routing;
#[cfg(feature = "direct-mlx")]
pub use moe::sorted_expert_shared_combination;
#[cfg(feature = "direct-mlx")]
pub use norms_and_rope::fused_norm_rope_and_gate;
#[cfg(feature = "direct-mlx")]
pub use norms_and_rope::mixer_out_channel_major_kernels;
#[cfg(feature = "direct-mlx")]
pub use projections::dense_projection;
#[cfg(feature = "direct-mlx")]
pub use projections::forward_contract;
#[cfg(feature = "direct-mlx")]
pub use projections::fused_projections;
#[cfg(feature = "direct-mlx")]
pub use projections::hadamard_rotation;
#[cfg(feature = "direct-mlx")]
pub use projections::signed_rotation_kernel;
#[cfg(feature = "direct-mlx")]
pub use projections::tensor_slicing;
#[cfg(feature = "direct-mlx")]
pub use quantized_kv::quantized_kv_attention;
#[cfg(feature = "direct-mlx")]
pub use weight_storage::compressed_lexicon;
#[cfg(feature = "direct-mlx")]
pub use weight_storage::decoder_layer_weights;
#[cfg(feature = "direct-mlx")]
pub use weight_storage::flash_next_attachments;
#[cfg(feature = "direct-mlx")]
pub use weight_storage::folded_ternary_weights;
#[cfg(feature = "direct-mlx")]
pub use weight_storage::streamed_layer_binding;
#[cfg(feature = "direct-mlx")]
pub use weight_storage::weight_binding_dtype;
#[cfg(feature = "direct-mlx")]
pub use weight_storage::weights_validation;
