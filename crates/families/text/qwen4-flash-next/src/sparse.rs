//! Flash-Next (`qwen4_exp`) sparse-attention indexer, block selection,
//! prefill/decode/paged/quantized Metal kernels, and tree verification.

#[cfg(feature = "direct-mlx")]
pub mod qsa_branch_and_bound_telemetry;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_branch_and_bound;
#[cfg(feature = "direct-mlx")]
pub(super) mod sparse_attention_gathered;
#[cfg(feature = "direct-mlx")]
pub(super) mod sparse_attention_indexer_folding;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_kernels;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_paged_kernels;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_prefill_bnb;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_prefill_kernels;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_proof;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_quantized_kernels;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_quantized_probe;
#[cfg(feature = "direct-mlx")]
pub(super) mod sparse_attention_sub_blocks;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_superblocks;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_tree;
#[cfg(feature = "direct-mlx")]
pub(super) mod sparse_attention_tree_geometry;
#[cfg(feature = "direct-mlx")]
pub(super) mod sparse_attention_tree_mask;
