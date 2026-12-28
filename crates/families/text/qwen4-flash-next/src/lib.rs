//! Qwen3.8-Flash-Next (`qwen4_exp`): the pieces it adds to the Qwen 3.5
//! decoder stack (issues #2533, #3376), organized by domain subsystem.
//! Everything it shares with Qwen 3.5 stays in the Qwen 3.5 modules; these
//! modules hold only what differs.

mod lanes;
#[cfg(feature = "direct-mlx")]
pub(crate) mod metal_kernels;
mod ngram;
mod sparse;
#[cfg(feature = "direct-mlx")]
pub mod sparse_kv_offload;
mod state;

#[cfg(feature = "direct-mlx")]
pub use lanes::{
    centered_norm, hc_decode_kernels, hc_decode_proof, hyper_connection, lane_mixing_kernels,
    lane_mixing_proof,
};
pub use ngram::{ngram_hashing, ngram_table_geometry};
#[cfg(feature = "direct-mlx")]
pub use ngram::{ngram_lane_gate_kernel, ngram_layer, ngram_row_memo, ngram_table, ngram_tree};
#[cfg(feature = "direct-mlx")]
use sparse::sparse_attention_sub_blocks;
#[cfg(feature = "direct-mlx")]
pub use sparse::{
    qsa_branch_and_bound_telemetry, sparse_attention, sparse_attention_branch_and_bound,
    sparse_attention_kernels, sparse_attention_paged_kernels, sparse_attention_prefill_bnb,
    sparse_attention_prefill_kernels, sparse_attention_proof, sparse_attention_quantized_kernels,
    sparse_attention_quantized_probe, sparse_attention_superblocks, sparse_attention_tree,
};
#[cfg(feature = "direct-mlx")]
pub use state::model_base_ext::Qwen4ExpModelBaseExt;
pub use state::persistence;
#[cfg(feature = "direct-mlx")]
pub use state::{
    accelerators, drafted_rows_rewind, flash_next_mtp_head_binding, growing_sequence,
    layer_weights, model_base_ext, mtp_head_weights, request_state, turn_checkpoint,
};

#[cfg(feature = "direct-mlx")]
use engine_core::*;
