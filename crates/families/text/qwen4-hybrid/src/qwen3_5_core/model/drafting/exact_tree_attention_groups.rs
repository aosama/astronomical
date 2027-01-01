//! A draft tree's full attention scored a few rows a call through MLX, so
//! that every row gets the bits MLX's one-row step gives (issue #2599).
//!
//! This is the path of a target the row-exact kernel does not serve: a GPU
//! without the matrix-unit kernels, or an attention shape the kernel is not
//! proven on. A dense target the kernel serves attends its trees and its
//! one-token steps through the kernel instead (`one_row_exact_attention`),
//! because these groups read the whole context once a call.

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::model::Qwen3_5ModelBase;
use crate::qwen3_5_core::model::tree_layer_attention::TreeRowInputs;

/// Query vectors one call of MLX's vector attention kernel serves, and the
/// most query rows it takes: `scaled_dot_product_attention.cpp` in MLX 0.32.5
/// uses that kernel while the rows are at most 8 and rows times query heads
/// a key-value head are at most 32. Beyond that a call with an array mask,
/// which a tree's attention passes, takes a matrix kernel (MLX 0.32.5's
/// split kernel for more query vectors serves unmasked calls only).
const MLX_VECTOR_ATTENTION_QUERY_VECTORS: u32 = 32;
const MLX_VECTOR_ATTENTION_MOST_ROWS: u32 = 8;

/// The most query rows one call of MLX's attention scores with the bits a
/// one-row step gives: as many as still take the kernel a one-row step
/// takes. 5 on the dense 27B (6 query heads a key-value head), 4 on the
/// 35B-A3B (8). The by-layer journeys of `cargo measure dflash2-row-exactness`
/// read a 16-row tree bit-equal to the one-token step in groups of 4 and 5
/// on the dense 27B, and not in groups of 6 or 8.
#[must_use]
pub fn most_tree_rows_an_exact_attention_call_takes(
    query_head_count: u32,
    key_value_head_count: u32,
) -> i32 {
    let query_heads_a_key_value_head = (query_head_count / key_value_head_count.max(1)).max(1);
    let row_count = (MLX_VECTOR_ATTENTION_QUERY_VECTORS / query_heads_a_key_value_head)
        .clamp(1, MLX_VECTOR_ATTENTION_MOST_ROWS);
    row_count as i32
}

/// Whether MLX's fallback masked tree attention should split a tree across
/// multiple `sdpa_vector` calls (`<= most_tree_rows_an_exact_attention_call_takes`
/// rows each) to match one-row rounding bit for bit.
///
/// Splitting only buys bit-exact greedy parity when projections are also
/// row-exact (`has_register_ordered_projections == true`). On GPUs without M5
/// matrix units (issue #2649), projections stay in MLX's own affine layout and
/// replies are held to rounding as mixture-of-experts targets are, so splitting
/// reads the entire `astro_decoder_state_cache` KV slab 2–4x per full-attention
/// layer for no exactness gain (on Dense 27B: 34.6 vs 19.2 ms at 2K keys and
/// 61.7 vs 33.9 ms at 10K keys). One masked SDPA call reads the KV slab once.
#[must_use]
pub(in crate::qwen3_5_core::model) const fn should_split_mlx_tree_attention_into_exact_row_groups(
    has_register_ordered_projections: bool,
) -> bool {
    has_register_ordered_projections
}

/// Whether `row_exact_tree_attention` should serve a tree pass at
/// `context_offset`.
///
/// Whenever `row_count` exceeds `most_tree_rows_an_exact_attention_call_takes`
/// (e.g. `Q = 6, 8` at `GQA = 8` or `Q >= 3` at `GQA = 16`), MLX's exact-group
/// fallback splits the tree across multiple `sdpa_vector` dispatches plus
/// query/mask slices and a concatenation, rereading the KV slab 2–4x; 12-round
/// `mlx-performance-profiler` verdicts across 10 Qwen 4 layers proved
/// `row_exact_tree_attention` wins `-67.4%` to `-82.8%` GPU time (12/12 rounds)
/// from `context_offset = 128` through `1,536`. Single-group widths (`Q <= 4`
/// at `GQA = 8`) keep `minimum_context_tokens` unless the target always attends
/// row-exactly.
#[must_use]
pub(in crate::qwen3_5_core::model) fn should_use_row_exact_tree_attention_at_context(
    context_offset: i32,
    row_count: i32,
    query_head_count: u32,
    key_value_head_count: u32,
    attends_row_exactly_everywhere: bool,
    minimum_context_tokens: i32,
) -> bool {
    if attends_row_exactly_everywhere || context_offset >= minimum_context_tokens {
        return true;
    }
    row_count > most_tree_rows_an_exact_attention_call_takes(query_head_count, key_value_head_count)
}

impl Qwen3_5ModelBase {
    /// MLX's masked attention over the tree's rows: a single call reading the
    /// `astro_decoder_state_cache` KV slabs once when projections stay in MLX's
    /// layout (non-M5 GPUs, issue #2649), or split into exact vector-attention
    /// row groups when projections are register-ordered (issue #2599).
    pub(in crate::qwen3_5_core::model) fn masked_tree_attention(
        &self,
        tree: &TreeRowInputs,
        rotated_queries: &MlxArray,
        active_keys: &MlxArray,
        active_values: &MlxArray,
        scale: f32,
    ) -> Result<MlxArray, TextExecutionError> {
        if !should_split_mlx_tree_attention_into_exact_row_groups(
            self.optional_accelerators
                .register_ordered_matmul_kernels
                .is_some(),
        ) {
            return Ok(self.runtime.masked_scaled_dot_product_attention(
                rotated_queries,
                active_keys,
                active_values,
                scale,
                tree.fallback_attention_mask(&self.runtime)?,
            )?);
        }
        self.masked_attention_in_exact_row_groups(
            tree,
            rotated_queries,
            active_keys,
            active_values,
            scale,
        )
    }

    /// MLX's masked attention over the tree's rows, a few rows a call
    /// (issue #2599).
    ///
    /// MLX's attention changes kernels with the number of query rows, and
    /// the two kernels round differently, so a row scored among sixteen
    /// does not get the bits its one-row step gives and a near-tied pick
    /// can flip. A dense target drafts trees of about sixteen rows, so its
    /// rows are scored in groups small enough for the one-row kernel
    /// (`most_tree_rows_an_exact_attention_call_takes`) and joined: with
    /// the projections and the DeltaNet steps already row-exact, a drafted
    /// greedy reply then equals the plain one.
    ///
    /// It is not free, and its cost grows with the context, because every
    /// call reads all of it. Dense 27B, four calls a full-attention layer
    /// against one: the verify pass cost 88 ms a round against 79 after a
    /// 2,000-token prompt, and over the 16 attention layers alone 34.6 ms
    /// against 19.2 at 2,048 keys and 61.7 against 33.9 at 10,240
    /// (`cargo measure row-exact-tree-attention`). The row-exact kernel
    /// costs 11.0 and 18.1 ms there, which is why a target it serves does
    /// not come this way.
    pub(in crate::qwen3_5_core::model) fn masked_attention_in_exact_row_groups(
        &self,
        tree: &TreeRowInputs,
        rotated_queries: &MlxArray,
        active_keys: &MlxArray,
        active_values: &MlxArray,
        scale: f32,
    ) -> Result<MlxArray, TextExecutionError> {
        let most_rows_a_call = most_tree_rows_an_exact_attention_call_takes(
            self.config.query_head_count(),
            self.config.key_value_head_count(),
        );
        let mut attended_groups = Vec::new();
        let mut first_row = 0;
        while first_row < tree.row_count {
            let end_row = (first_row + most_rows_a_call).min(tree.row_count);
            let (group_queries, group_mask) =
                self.tree_row_group(rotated_queries, tree, first_row, end_row)?;
            attended_groups.push(self.runtime.masked_scaled_dot_product_attention(
                &group_queries,
                active_keys,
                active_values,
                scale,
                &group_mask,
            )?);
            first_row = end_row;
        }
        if attended_groups.len() == 1 {
            return attended_groups
                .pop()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "a draft tree has no rows to attend over",
                });
        }
        let attended_group_references: Vec<&MlxArray> = attended_groups.iter().collect();
        Ok(self
            .runtime
            .concatenate_axis(&attended_group_references, 2)?)
    }

    /// The queries and the mask rows of tree rows `first_row..end_row`. A
    /// group that is the whole tree (a mixture-of-experts target's 4-row
    /// round) takes both as they are, with no slice in its graph.
    fn tree_row_group(
        &self,
        rotated_queries: &MlxArray,
        tree: &TreeRowInputs,
        first_row: i32,
        end_row: i32,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let fallback_mask = tree.fallback_attention_mask(&self.runtime)?;
        if first_row == 0 && end_row == tree.row_count {
            return Ok((rotated_queries.retain()?, fallback_mask.retain()?));
        }
        let query_shape = rotated_queries.shape();
        let group_queries = self.runtime.slice(
            rotated_queries,
            &[0, 0, first_row, 0],
            &[query_shape[0], query_shape[1], end_row, query_shape[3]],
            &[1, 1, 1, 1],
        )?;
        let mask_shape = fallback_mask.shape();
        let mask_row_axis = mask_shape.len() - 2;
        let mut mask_starts = vec![0; mask_shape.len()];
        let mut mask_stops = mask_shape.clone();
        mask_starts[mask_row_axis] = first_row;
        mask_stops[mask_row_axis] = end_row;
        let group_mask = self.runtime.slice(
            fallback_mask,
            &mask_starts,
            &mask_stops,
            &vec![1; mask_shape.len()],
        )?;
        Ok((group_queries, group_mask))
    }
}

#[cfg(test)]
#[path = "exact_tree_attention_groups_tests.rs"]
mod exact_tree_attention_groups_tests;
