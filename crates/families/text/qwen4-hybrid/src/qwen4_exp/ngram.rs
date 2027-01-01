//! Flash-Next (`qwen4_exp`) SSD-backed n-gram table hashing, layout, host batching,
//! memoization, tree lookup, and layer execution.

pub mod ngram_hashing;
#[cfg(feature = "direct-mlx")]
pub(super) mod ngram_host_batch;
#[cfg(feature = "direct-mlx")]
pub mod ngram_lane_gate_kernel;
#[cfg(feature = "direct-mlx")]
pub mod ngram_layer;
#[cfg(feature = "direct-mlx")]
pub mod ngram_row_memo;
#[cfg(feature = "direct-mlx")]
pub mod ngram_table;
pub use qwen_format::configuration::ngram_table_geometry;
#[cfg(feature = "direct-mlx")]
pub mod ngram_tree;
