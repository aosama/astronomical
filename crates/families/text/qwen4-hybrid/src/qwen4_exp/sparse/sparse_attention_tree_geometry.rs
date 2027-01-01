//! Host-side sparse block geometry for Flash-Next branching draft-tree
//! verification (`sparse_attention_tree`).

use mlx_bridge::MlxArray;

use super::super::ngram_hashing::ancestor_row_chain;

/// Per-layer sparse-attention tensors retained between tree verification and commit.
pub struct TreeSparseAttentionRows {
    /// Storage-encoded rotated keys (`[1, kv_heads, rows, head_dim]` in plain
    /// KV mode, or quantized storage representation when KV quantization is enabled).
    pub rotated_keys: MlxArray,
    /// Storage-encoded transposed values (`[1, kv_heads, rows, head_dim]` in
    /// plain KV mode, or quantized storage representation when KV quantization is enabled).
    pub transposed_values: MlxArray,
    /// `[1, rows, indexer_head_dim]` raw unrotated indexer keys for commit folding.
    pub raw_indexer_keys: MlxArray,
    pub layer_index: usize,
}

/// Host-side geometry describing how each tree row maps onto past complete
/// blocks, any extra blocks completed along its ancestor chain, and its
/// remaining unfinished tail.
pub(super) struct TreeSparseBlockGeometry {
    pub(super) row_count: i32,
    pub(super) past_complete_blocks: i32,
    pub(super) past_tail_len: i32,
    pub(super) max_extra_blocks: i32,
    pub(super) extra_blocks_per_row: Vec<i32>,
    pub(super) complete_blocks_per_row: Vec<i32>,
    /// For each extra slot `0..max_extra_blocks`, `[row_count * compress_ratio]`
    /// indices into `concat([past_tail, tree_indexer_keys], axis=1)`.
    pub(super) extra_block_source_indices: Vec<Vec<i32>>,
    /// `[row_count * (past_tail_len + row_count)]`: block ID in `0..all_blocks`
    /// that gates each tail/tree column, or `-1` if always visible (unfinished
    /// tail of row's own chain), or `-2` if never visible (non-ancestor tree row).
    pub(super) suffix_column_gate_blocks: Vec<i32>,
}

pub(super) fn build_tree_sparse_block_geometry(
    parent_rows: &[Option<usize>],
    context_offset: i32,
    compress_ratio: i32,
) -> TreeSparseBlockGeometry {
    let row_count = parent_rows.len();
    let past_complete_blocks = context_offset / compress_ratio;
    let past_tail_len = context_offset % compress_ratio;
    let mut ancestors_by_row = Vec::with_capacity(row_count);
    let mut extra_blocks_per_row = Vec::with_capacity(row_count);
    let mut complete_blocks_per_row = Vec::with_capacity(row_count);
    for row_index in 0..row_count {
        let chain = ancestor_row_chain(parent_rows, row_index);
        let suffix_len = past_tail_len + chain.len() as i32;
        let extra = suffix_len / compress_ratio;
        extra_blocks_per_row.push(extra);
        complete_blocks_per_row.push(past_complete_blocks + extra);
        ancestors_by_row.push(chain);
    }
    let max_extra_blocks = extra_blocks_per_row.iter().copied().max().unwrap_or(0);
    let extra_block_source_indices = build_extra_block_source_indices(
        &ancestors_by_row,
        &extra_blocks_per_row,
        past_tail_len,
        max_extra_blocks,
        compress_ratio,
    );
    let suffix_column_gate_blocks = build_suffix_column_gate_blocks(
        &ancestors_by_row,
        &extra_blocks_per_row,
        past_complete_blocks,
        past_tail_len,
        compress_ratio,
    );
    TreeSparseBlockGeometry {
        row_count: row_count as i32,
        past_complete_blocks,
        past_tail_len,
        max_extra_blocks,
        extra_blocks_per_row,
        complete_blocks_per_row,
        extra_block_source_indices,
        suffix_column_gate_blocks,
    }
}

fn build_extra_block_source_indices(
    ancestors_by_row: &[Vec<usize>],
    extra_blocks_per_row: &[i32],
    past_tail_len: i32,
    max_extra_blocks: i32,
    compress_ratio: i32,
) -> Vec<Vec<i32>> {
    let row_count = ancestors_by_row.len();
    let mut by_slot = Vec::with_capacity(max_extra_blocks as usize);
    for slot in 0..max_extra_blocks {
        let mut indices = Vec::with_capacity(row_count * compress_ratio as usize);
        for (row_index, chain) in ancestors_by_row.iter().enumerate() {
            if slot < extra_blocks_per_row[row_index] {
                let start = slot * compress_ratio;
                for offset in 0..compress_ratio {
                    let suffix_token_offset = start + offset;
                    let source_key_index = if suffix_token_offset < past_tail_len {
                        suffix_token_offset
                    } else {
                        past_tail_len + chain[(suffix_token_offset - past_tail_len) as usize] as i32
                    };
                    indices.push(source_key_index);
                }
            } else {
                indices.extend(std::iter::repeat_n(0_i32, compress_ratio as usize));
            }
        }
        by_slot.push(indices);
    }
    by_slot
}

fn build_suffix_column_gate_blocks(
    ancestors_by_row: &[Vec<usize>],
    extra_blocks_per_row: &[i32],
    past_complete_blocks: i32,
    past_tail_len: i32,
    compress_ratio: i32,
) -> Vec<i32> {
    let row_count = ancestors_by_row.len();
    let suffix_columns = past_tail_len as usize + row_count;
    let mut gates = vec![-2_i32; row_count * suffix_columns];
    for (row_index, chain) in ancestors_by_row.iter().enumerate() {
        let row_base = row_index * suffix_columns;
        let completed_suffix_tokens = extra_blocks_per_row[row_index] * compress_ratio;
        for tail_column_index in 0..past_tail_len {
            gates[row_base + tail_column_index as usize] =
                if tail_column_index < completed_suffix_tokens {
                    past_complete_blocks + tail_column_index / compress_ratio
                } else {
                    -1
                };
        }
        for (depth, &tree_row) in chain.iter().enumerate() {
            let suffix_token_offset = past_tail_len + depth as i32;
            let tree_column_index = past_tail_len as usize + tree_row;
            gates[row_base + tree_column_index] = if suffix_token_offset < completed_suffix_tokens {
                past_complete_blocks + suffix_token_offset / compress_ratio
            } else {
                -1
            };
        }
    }
    gates
}

#[cfg(test)]
#[path = "sparse_attention_tree_tests.rs"]
mod sparse_attention_tree_tests;
