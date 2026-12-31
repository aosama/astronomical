//! Re-exports of family-neutral row-exact tree and single-row full-attention
//! kernels from `model-primitives`.

#[cfg(feature = "direct-mlx")]
pub use model_primitives::row_exact_attention::{
    row_exact_one_row_attention, row_exact_tree_attention,
};
