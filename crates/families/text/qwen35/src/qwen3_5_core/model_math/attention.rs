//! Row-exact tree and single-row full-attention kernels and math for Qwen3.5.

#[cfg(feature = "direct-mlx")]
pub mod row_exact_one_row_attention;
#[cfg(all(test, feature = "direct-mlx"))]
pub(in crate::qwen3_5_core::model_math) mod row_exact_one_row_attention_tests;
#[cfg(feature = "direct-mlx")]
pub mod row_exact_tree_attention;
#[cfg(feature = "direct-mlx")]
pub(in crate::qwen3_5_core::model_math) mod row_exact_tree_attention_launch;
#[cfg(all(test, feature = "direct-mlx"))]
pub(in crate::qwen3_5_core::model_math) mod row_exact_tree_attention_tests;
