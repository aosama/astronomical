//! Row-exact tree and single-row full-attention Metal kernels.

#[cfg(feature = "direct-mlx")]
pub mod causal_prefill_sdpa_d256;
#[cfg(all(test, feature = "direct-mlx"))]
mod causal_prefill_sdpa_d256_tests;
#[cfg(feature = "direct-mlx")]
pub mod row_exact_one_row_attention;
#[cfg(all(test, feature = "direct-mlx"))]
mod row_exact_one_row_attention_tests;
#[cfg(feature = "direct-mlx")]
pub mod row_exact_tree_attention;
#[cfg(feature = "direct-mlx")]
pub mod row_exact_tree_attention_launch;
#[cfg(all(test, feature = "direct-mlx"))]
mod row_exact_tree_attention_tests;
