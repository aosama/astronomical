//! Draft-tree verification, exact tree-attention groups, and row boundaries.

#[cfg(feature = "direct-mlx")]
pub mod draft_tree_verification;
#[cfg(feature = "direct-mlx")]
pub mod drafted_row_boundaries;
#[cfg(feature = "direct-mlx")]
pub mod exact_tree_attention_groups;
#[cfg(feature = "direct-mlx")]
pub mod lazy_tree_attention_mask;
#[cfg(feature = "direct-mlx")]
pub mod tree_attention_measurement;
#[cfg(feature = "direct-mlx")]
pub mod tree_layer_attention;
