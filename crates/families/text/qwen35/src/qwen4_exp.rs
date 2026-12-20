//! Qwen3.8-Flash-Next (`qwen4_exp`): the pieces it adds to the Qwen 3.5
//! decoder stack (issue #2533). Everything it shares with Qwen 3.5 stays in
//! the Qwen 3.5 modules; these modules hold only what differs.

#[cfg(feature = "direct-mlx")]
pub mod centered_norm;
#[cfg(feature = "direct-mlx")]
pub mod drafted_rows_rewind;
#[cfg(feature = "direct-mlx")]
pub mod growing_sequence;
#[cfg(feature = "direct-mlx")]
pub mod hc_decode_kernels;
#[cfg(feature = "direct-mlx")]
pub mod hc_decode_proof;
#[cfg(feature = "direct-mlx")]
pub mod hyper_connection;
#[cfg(feature = "direct-mlx")]
mod hyper_connection_composed;
#[cfg(feature = "direct-mlx")]
pub mod lane_mixing_kernels;
#[cfg(feature = "direct-mlx")]
pub mod lane_mixing_proof;
#[cfg(feature = "direct-mlx")]
pub mod layer_weights;
#[cfg(feature = "direct-mlx")]
pub mod mtp_head_weights;
pub mod ngram_hashing;
#[cfg(feature = "direct-mlx")]
mod ngram_host_batch;
#[cfg(feature = "direct-mlx")]
pub mod ngram_lane_gate_kernel;
#[cfg(feature = "direct-mlx")]
pub mod ngram_layer;
#[cfg(feature = "direct-mlx")]
pub mod ngram_row_memo;
#[cfg(feature = "direct-mlx")]
pub mod ngram_table;
pub mod ngram_table_geometry;
#[cfg(feature = "direct-mlx")]
pub mod ngram_tree;
pub mod persistence;
#[cfg(feature = "direct-mlx")]
pub mod request_state;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention;
#[cfg(feature = "direct-mlx")]
mod sparse_attention_gathered;
#[cfg(feature = "direct-mlx")]
mod sparse_attention_indexer_folding;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_kernels;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_paged_kernels;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_prefill_kernels;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_proof;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_quantized_kernels;
#[cfg(feature = "direct-mlx")]
mod sparse_attention_sub_blocks;
#[cfg(feature = "direct-mlx")]
pub mod sparse_attention_tree;
#[cfg(feature = "direct-mlx")]
mod sparse_attention_tree_geometry;
#[cfg(feature = "direct-mlx")]
pub mod sparse_kv_offload;
#[cfg(feature = "direct-mlx")]
pub mod turn_checkpoint;
