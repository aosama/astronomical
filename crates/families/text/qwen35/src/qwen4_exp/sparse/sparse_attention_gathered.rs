//! Exact gathered Qwen Sparse Attention (QSA) for long-context decode and
//! multi-row speculative verification (`1..=16` query rows past the indexer
//! token budget).
//!
//! Adapted from the gathered QSA decode path in oMLX's `qsa_fast.py`
//! (`contiguous_causal_gathered_qsa_decode`, Apache-2.0): instead of building a
//! dense `[1, 1, Q, K]` boolean mask over the entire context length `K` and
//! running masked SDPA over all `K` keys, sorts each query's top
//! `kept_block_count` complete blocks into ascending chronological order,
//! gathers only those `budget` tokens plus the `0..compress_ratio-1` unfinished
//! tail tokens, and runs SDPA over `O(budget)` keys. Because selected blocks
//! are sorted chronologically, the attended key sequence matches dense masked
//! SDPA identically.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use crate::qwen3_5_core::model::Qwen3_5ModelBase;

use super::sparse_attention::{IndexerQueries, SubBlockIndexerKeys};

/// Gathering per-query K/V copies reads `query_count * budget` rows, writes
/// `query_count * budget` rows, and then reads `query_count * budget` rows in
/// batched SDPA (~3x DRAM amplification per query row), whereas dense masked
/// SDPA scans the shared `key_count` KV sequence once across all query rows.
/// Profiling at 5,329 tokens on Qwen4-35B-A3B showed premature gathering at
/// M=3 (`24.01 ms`) was slower than dense masked SDPA at M=4 (`23.68 ms`).
const GATHER_KV_DRAM_AMPLIFICATION_FACTOR: i32 = 3;

/// True when `query_count` and `key_count` lie past the crossover where
/// gathering `<= budget + compress_ratio - 1` K/V rows per query beats scanning
/// all `key_count` keys once with a dense mask.
#[must_use]
pub(super) fn should_use_gathered_sparse_attention(
    query_count: i32,
    key_count: i32,
    kept_block_count: i32,
    compress_ratio: i32,
) -> bool {
    if query_count > super::sparse_attention_kernels::SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS {
        return false;
    }
    let Some(token_budget) = super::sparse_attention_kernels::sparse_token_budget(
        query_count,
        kept_block_count,
        compress_ratio,
    ) else {
        return false;
    };
    let crossover_key_count = token_budget
        .saturating_mul(GATHER_KV_DRAM_AMPLIFICATION_FACTOR)
        .saturating_mul(query_count);
    key_count > crossover_key_count
}

impl Qwen3_5ModelBase {
    pub(in crate::qwen4_exp) fn select_sparse_blocks_for_sub_block(
        &self,
        sub_block_indexer_queries: &IndexerQueries,
        sub_block_indexer_keys: &SubBlockIndexerKeys<'_>,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<(MlxArray, MlxArray, MlxArray, i32), TextExecutionError> {
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        let kept_block_count = architecture.indexer_selected_block_count() as i32;
        let (query_ends, complete_counts) =
            self.query_ends_and_complete_counts(sub_block_indexer_queries, compress_ratio)?;
        let kept_blocks = self.highest_scoring_blocks(
            sub_block_indexer_queries,
            sub_block_indexer_keys,
            &complete_counts,
            kept_block_count,
            architecture,
        )?;
        Ok((query_ends, complete_counts, kept_blocks, compress_ratio))
    }

    /// Invokes the in-place `sparse_block_sdpa` kernel (or its quantized
    /// counterpart when `astro_decoder_state_cache` is quantized).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_in_place_sparse_block_sdpa(
        &self,
        queries: &MlxArray,
        kv_slabs: (&MlxArray, &MlxArray),
        kept_blocks: &MlxArray,
        query_ends: &MlxArray,
        complete_counts: &MlxArray,
        compress_ratio: i32,
        attention_scale: f32,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let kv_format = self.active_kv_cache_format();
        if kv_format.is_quantized() {
            // The quantized sparse block SDPA kernel uses SPLIT_K = 4..32 for
            // decode and speculative verify (Q <= 16). Larger prefill sub-blocks
            // (Q > 16) return None so callers use the bounded sub-blocked path
            // instead of allocating gigabytes of split-K partial buffers.
            if queries.shape().get(2).copied().unwrap_or(0)
                > super::sparse_attention_kernels::SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS
            {
                return Ok(None);
            }
            let (Some(quant_kernels), Some(quant_sparse)) =
                (self.quantized_kv_kernels(), self.quantized_sparse_kernels())
            else {
                return Err(TextExecutionError::InvalidInput {
                    description: "quantized sparse attention requires proven quantized KV kernels",
                });
            };
            return Ok(Some(quant_sparse.attend_contiguous(
                &self.runtime,
                quant_kernels,
                &super::sparse_attention_quantized_kernels::QuantizedSparseBlockSdpaInputs {
                    queries,
                    key_slab: kv_slabs.0,
                    value_slab: kv_slabs.1,
                    kept_blocks,
                    query_ends,
                    complete_counts,
                    attention_scale,
                    compress_ratio,
                    kv_format,
                },
            )?));
        }
        let Some(sparse_kernels) = self.optional_accelerators.sparse_attention_kernels.as_ref()
        else {
            return Ok(None);
        };
        Ok(sparse_kernels.sparse_block_sdpa(
            &self.runtime,
            &super::sparse_attention_kernels::SparseBlockSdpaInputs {
                queries,
                key_slab: kv_slabs.0,
                value_slab: kv_slabs.1,
                kept_blocks,
                query_ends,
                complete_counts,
                compress_ratio,
                attention_scale,
            },
        )?)
    }

    /// Runs in-place block-indexed sparse GQA SDPA directly over contiguous
    /// `key_slab` and `value_slab`, avoiding block sorting and per-query K/V
    /// copies to DRAM. Returns `Ok(None)` when the kernel or its preconditions
    /// are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_in_place_sparse_attention(
        &self,
        sub_block_queries: &MlxArray,
        kv_slabs: (&MlxArray, &MlxArray),
        sub_block_indexer_queries: &IndexerQueries,
        sub_block_indexer_keys: &SubBlockIndexerKeys<'_>,
        attention_scale: f32,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let has_kernel = if self.active_kv_cache_format().is_quantized() {
            self.optional_accelerators
                .quantized_sparse_attention_kernels
                .is_some()
        } else {
            self.optional_accelerators
                .sparse_attention_kernels
                .is_some()
        };
        if !has_kernel {
            return Ok(None);
        }
        let (query_ends, complete_counts, kept_blocks, compress_ratio) = self
            .select_sparse_blocks_for_sub_block(
                sub_block_indexer_queries,
                sub_block_indexer_keys,
                architecture,
            )?;
        self.run_in_place_sparse_block_sdpa(
            sub_block_queries,
            kv_slabs,
            &kept_blocks,
            &query_ends,
            &complete_counts,
            compress_ratio,
            attention_scale,
        )
    }

    /// Runs exact gathered QSA over `sub_block_queries` (`[1, q_heads, Q, D]`)
    /// when all `Q` queries are strictly past the indexer budget.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_gathered_sparse_attention(
        &self,
        sub_block_queries: &MlxArray,
        active_sub_block_keys: &MlxArray,
        active_sub_block_values: &MlxArray,
        sub_block_indexer_queries: &IndexerQueries,
        sub_block_indexer_keys: &SubBlockIndexerKeys<'_>,
        sub_block_key_count: i32,
        attention_scale: f32,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let (query_ends, complete_counts, kept_blocks, compress_ratio) = self
            .select_sparse_blocks_for_sub_block(
                sub_block_indexer_queries,
                sub_block_indexer_keys,
                architecture,
            )?;
        let block_token_indices = sorted_kept_block_token_indices(
            &self.runtime,
            &kept_blocks,
            sub_block_indexer_queries.token_count,
            compress_ratio,
        )?;
        if sub_block_indexer_queries.token_count == 1 {
            return run_single_query_gathered_sdpa(
                &self.runtime,
                sub_block_queries,
                active_sub_block_keys,
                active_sub_block_values,
                &block_token_indices,
                sub_block_key_count,
                compress_ratio,
                attention_scale,
            );
        }
        run_multi_query_gathered_sdpa(
            &self.runtime,
            sub_block_queries,
            active_sub_block_keys,
            active_sub_block_values,
            &block_token_indices,
            &query_ends,
            &complete_counts,
            compress_ratio,
            attention_scale,
        )
    }
}

/// `[Q, kept_blocks * compress_ratio]` int32 token positions in chronological order.
pub(super) fn sorted_kept_block_token_indices(
    runtime: &MlxRuntime,
    kept_blocks: &MlxArray,
    query_count: i32,
    compress_ratio: i32,
) -> Result<MlxArray, TextExecutionError> {
    let kept_block_count = kept_blocks.shape()[2];
    let sorted_blocks = runtime.sort_axis(&runtime.astype(kept_blocks, MlxDtype::Int32)?, -1)?;
    let block_starts = runtime.astype(
        &runtime.multiply_scalar(&sorted_blocks, compress_ratio as f32)?,
        MlxDtype::Int32,
    )?;
    let offsets = runtime.reshape(
        &runtime.arange_i32(0, compress_ratio)?,
        &[1, 1, 1, compress_ratio],
    )?;
    let expanded = runtime.add(&runtime.expand_dims(&block_starts, -1)?, &offsets)?;
    Ok(runtime.reshape(&expanded, &[query_count, kept_block_count * compress_ratio])?)
}

/// Single-row decode path: gathers `budget + tail_len` chronological K/V rows
/// and calls unmasked `scaled_dot_product_attention` directly.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_single_query_gathered_sdpa(
    runtime: &MlxRuntime,
    queries: &MlxArray,
    active_keys: &MlxArray,
    active_values: &MlxArray,
    block_token_indices: &MlxArray,
    key_count: i32,
    compress_ratio: i32,
    attention_scale: f32,
) -> Result<MlxArray, TextExecutionError> {
    let token_budget = block_token_indices.shape()[1];
    let flat_block_tokens = runtime.reshape(block_token_indices, &[token_budget])?;
    let complete_key_len = (key_count / compress_ratio) * compress_ratio;
    let selected_tokens = if complete_key_len < key_count {
        let tail_tokens = runtime.arange_i32(complete_key_len, key_count)?;
        runtime.concatenate_axis(&[&flat_block_tokens, &tail_tokens], 0)?
    } else {
        flat_block_tokens
    };
    let selected_keys = runtime.take_axis(active_keys, &selected_tokens, 2)?;
    let selected_values = runtime.take_axis(active_values, &selected_tokens, 2)?;
    Ok(runtime.scaled_dot_product_attention(
        queries,
        &selected_keys,
        &selected_values,
        attention_scale,
    )?)
}

/// Multi-row verify path (`2..=16` rows): gathers `budget + compress_ratio - 1`
/// K/V rows per query and executes one batched masked SDPA over the compact
/// `[Q, kv_heads, gathered_len, D]` tensors.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_multi_query_gathered_sdpa(
    runtime: &MlxRuntime,
    queries: &MlxArray,
    active_keys: &MlxArray,
    active_values: &MlxArray,
    block_token_indices: &MlxArray,
    query_ends: &MlxArray,
    complete_counts: &MlxArray,
    compress_ratio: i32,
    attention_scale: f32,
) -> Result<MlxArray, TextExecutionError> {
    let query_count = block_token_indices.shape()[0];
    let token_budget = block_token_indices.shape()[1];
    let max_tail_tokens = (compress_ratio - 1).max(0);
    let (per_query_indices, gathered_mask) = if max_tail_tokens > 0 {
        append_padded_tail_indices_and_mask(
            runtime,
            block_token_indices,
            query_ends,
            complete_counts,
            query_count,
            token_budget,
            compress_ratio,
            max_tail_tokens,
        )?
    } else {
        (block_token_indices.retain()?, None)
    };
    let gathered_length = per_query_indices.shape()[1];
    let flat_indices = runtime.reshape(&per_query_indices, &[query_count * gathered_length])?;
    let key_value_head_count = active_keys.shape()[1];
    let head_dimension = active_keys.shape()[3];
    let gathered_keys = gather_batched_kv(
        runtime,
        active_keys,
        &flat_indices,
        query_count,
        key_value_head_count,
        gathered_length,
        head_dimension,
    )?;
    let gathered_values = gather_batched_kv(
        runtime,
        active_values,
        &flat_indices,
        query_count,
        key_value_head_count,
        gathered_length,
        head_dimension,
    )?;
    let batched_queries = runtime.transpose_axes(queries, &[2, 1, 0, 3])?;
    let batched_output = match gathered_mask {
        Some(mask) => runtime.masked_scaled_dot_product_attention(
            &batched_queries,
            &gathered_keys,
            &gathered_values,
            attention_scale,
            &mask,
        )?,
        None => runtime.scaled_dot_product_attention(
            &batched_queries,
            &gathered_keys,
            &gathered_values,
            attention_scale,
        )?,
    };
    Ok(runtime.transpose_axes(&batched_output, &[2, 1, 0, 3])?)
}

#[allow(clippy::too_many_arguments)]
fn append_padded_tail_indices_and_mask(
    runtime: &MlxRuntime,
    block_token_indices: &MlxArray,
    query_ends: &MlxArray,
    complete_counts: &MlxArray,
    query_count: i32,
    token_budget: i32,
    compress_ratio: i32,
    max_tail_tokens: i32,
) -> Result<(MlxArray, Option<MlxArray>), TextExecutionError> {
    let tail_starts = runtime.astype(
        &runtime.multiply_scalar(
            &runtime.reshape(complete_counts, &[query_count, 1])?,
            compress_ratio as f32,
        )?,
        MlxDtype::Int32,
    )?;
    let tail_offsets = runtime.reshape(
        &runtime.arange_i32(0, max_tail_tokens)?,
        &[1, max_tail_tokens],
    )?;
    let raw_tail_indices = runtime.add(&tail_starts, &tail_offsets)?;
    let query_ends_column = runtime.reshape(query_ends, &[query_count, 1])?;
    let tail_valid = runtime.less(&raw_tail_indices, &query_ends_column)?;
    let zero_index = runtime.zeros(&[1, 1], MlxDtype::Int32)?;
    let safe_tail_indices = runtime.where_select(&tail_valid, &raw_tail_indices, &zero_index)?;
    let per_query_indices =
        runtime.concatenate_axis(&[block_token_indices, &safe_tail_indices], 1)?;
    let block_valid = runtime.ones(&[query_count, token_budget], MlxDtype::Bool)?;
    let combined_mask = runtime.concatenate_axis(&[&block_valid, &tail_valid], 1)?;
    let shaped_mask = runtime.reshape(
        &combined_mask,
        &[query_count, 1, 1, token_budget + max_tail_tokens],
    )?;
    Ok((per_query_indices, Some(shaped_mask)))
}

fn gather_batched_kv(
    runtime: &MlxRuntime,
    active_tensor: &MlxArray,
    flat_indices: &MlxArray,
    query_count: i32,
    key_value_head_count: i32,
    gathered_length: i32,
    head_dimension: i32,
) -> Result<MlxArray, TextExecutionError> {
    let gathered = runtime.take_axis(active_tensor, flat_indices, 2)?;
    let reshaped = runtime.reshape(
        &gathered,
        &[
            key_value_head_count,
            query_count,
            gathered_length,
            head_dimension,
        ],
    )?;
    Ok(runtime.transpose_axes(&reshaped, &[1, 0, 2, 3])?)
}

#[cfg(test)]
#[path = "sparse_attention_gathered_tests.rs"]
mod sparse_attention_gathered_tests;
