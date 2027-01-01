//! Branching draft-tree forward and commit for Flash-Next's Qwen Sparse
//! Attention (QSA) layers.
//!
//! Below the indexer token budget (`<= 2,048` tokens), every tree row attends
//! through the shared exact tree attention path (`tree_attention`). Past the
//! budget, linear-chain trees take the in-place `sparse_block_sdpa` fast path
//! when all rows are strictly past the sparse crossover, while branching and
//! crossover-straddling trees score all completed past blocks plus any 1–2
//! blocks completed along each row's ancestor chain, build an exact sparse tree
//! mask over `[past_keys, tree_keys]`, and run one batched masked SDPA reading
//! the shared `astro_decoder_state_cache` sequence once across all tree rows.
//! Both `astro_decoder_state_cache` and `IndexerLayerState` stay committed only
//! to the kept chain on `commit_tree_sparse_attention_rows`.

use engine_core::speculative_decoding::tree_rows::TreeRows;
use mlx_bridge::{MlxArray, MlxDtype};
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use crate::qwen3_5_core::model::tree_layer_attention::TreeRowInputs;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights;
use crate::qwen4_exp::astro_decoder_state_cache::FullAttentionKeyValueState;

use super::super::layer_weights::SparseAttentionIndexerWeights;
use super::super::request_state::IndexerLayerState;
use super::sparse_attention::{
    IndexerQueries, SparseAttentionIndexerForwardOptions, SubBlockIndexerKeys,
};
use super::sparse_attention_tree_geometry::{
    TreeSparseBlockGeometry, build_tree_sparse_block_geometry,
};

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

impl crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef<'_> {
    /// Runs one Flash-Next QSA full-attention layer over `tree_rows` without
    /// mutating `indexer_state` (`astro_decoder_state_cache` appends all rows
    /// and is truncated to the kept chain on commit).
    #[allow(clippy::too_many_arguments)]
    pub fn tree_sparse_full_attention(
        &self,
        block_input: &MlxArray,
        tree_rows: &TreeRows,
        tree: &TreeRowInputs,
        layer_index: usize,
        full_weights: &Qwen3_5FullAttentionWeights,
        indexer: &SparseAttentionIndexerWeights,
        key_value_state: &mut FullAttentionKeyValueState,
        indexer_state: Option<&IndexerLayerState>,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<(MlxArray, TreeSparseAttentionRows), TextExecutionError> {
        let projected =
            self.project_fused_qkv_and_indexer(None, block_input, full_weights, Some(indexer))?;
        let inputs = self.rotated_attention_inputs_with_optional_combined(
            block_input,
            projected.precomputed_qkv(),
            tree.row_count,
            0,
            full_weights,
            Some(&tree.positions),
        )?;
        let context_offset = key_value_state.offset_tokens();
        let (stored_keys, stored_values) =
            self.encode_kv_tensors_for_storage(&inputs.rotated_keys, &inputs.transposed_values)?;
        let (active_keys, active_values) = key_value_state.update_and_fetch(
            &self.runtime,
            &stored_keys,
            &stored_values,
            context_offset,
        )?;
        let (attended, raw_indexer_keys) = self.attend_tree_sparse_or_dense(
            block_input,
            projected.indexer_qk.as_ref(),
            &inputs.rotated_queries,
            (&active_keys, &active_values),
            key_value_state,
            indexer_state,
            indexer,
            tree_rows,
            tree,
            context_offset,
            architecture,
        )?;
        let projected = self.project_gated_sparse_attention_output(
            None,
            &attended,
            &inputs.output_gate,
            tree.row_count,
            full_weights,
        )?;
        Ok((
            projected,
            TreeSparseAttentionRows {
                rotated_keys: stored_keys,
                transposed_values: stored_values,
                raw_indexer_keys,
                layer_index,
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_tree_sparse_or_dense(
        &self,
        block_input: &MlxArray,
        precomputed_indexer_qk: Option<&MlxArray>,
        rotated_queries: &MlxArray,
        active_key_values: (&MlxArray, &MlxArray),
        key_value_state: &FullAttentionKeyValueState,
        indexer_state: Option<&IndexerLayerState>,
        indexer: &SparseAttentionIndexerWeights,
        tree_rows: &TreeRows,
        tree: &TreeRowInputs,
        context_offset: i32,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let scale = self.attention_logit_scale();
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        let kept_block_count = architecture.indexer_selected_block_count() as i32;
        let geometry = build_tree_sparse_block_geometry(
            &tree_rows.parent_rows,
            context_offset,
            compress_ratio,
        );
        let max_complete_blocks = geometry
            .complete_blocks_per_row
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        if max_complete_blocks <= kept_block_count {
            let raw_indexer_keys = self.raw_indexer_keys_only(
                block_input,
                precomputed_indexer_qk,
                indexer,
                architecture,
            )?;
            let attended = self.tree_attention(
                rotated_queries,
                active_key_values,
                key_value_state,
                context_offset,
                tree,
                scale,
            )?;
            return Ok((attended, raw_indexer_keys));
        }
        let (raw_indexer_queries, raw_indexer_keys) =
            self.indexer_projections(block_input, precomputed_indexer_qk, indexer, architecture)?;
        let layer_state = indexer_state.ok_or(TextExecutionError::InvalidInput {
            description: "sparse tree attention past the indexer budget requires indexer state",
        })?;
        let attended = self.sparse_tree_masked_attention(
            rotated_queries,
            active_key_values,
            key_value_state,
            &raw_indexer_queries,
            &raw_indexer_keys,
            layer_state,
            indexer,
            tree_rows.is_linear_chain(),
            context_offset,
            tree,
            &geometry,
            scale,
            architecture,
        )?;
        Ok((attended, raw_indexer_keys))
    }

    /// Commits only `kept_row_indices` into both `key_value_state` and `indexer_state`.
    ///
    /// When `kept_rows` is a contiguous prefix `0..k` (every linear causal chain
    /// commit), rows `0..k` are already in place in `key_value_state` at
    /// `context_offset..context_offset + k`, so truncating the logical offset
    /// skips both `take_axis` gathers and both full-slab `SliceUpdate` launches.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_tree_sparse_attention_rows(
        &self,
        rows: TreeSparseAttentionRows,
        kept_rows: &[usize],
        kept_row_indices: &MlxArray,
        context_offset: i32,
        key_value_state: &mut FullAttentionKeyValueState,
        indexer_state: &mut Option<IndexerLayerState>,
        indexer: &SparseAttentionIndexerWeights,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<(), TextExecutionError> {
        let runtime = &self.runtime;
        let kept_count =
            i32::try_from(kept_rows.len()).map_err(|_| TextExecutionError::InvalidInput {
                description: "kept row count exceeds the MLX int32 range",
            })?;
        let is_contiguous_prefix =
            crate::qwen3_5_core::model::tree_layer_attention::commit_tree_key_value_rows(
                runtime,
                key_value_state,
                &rows.rotated_keys,
                &rows.transposed_values,
                kept_rows,
                kept_row_indices,
                context_offset,
            )?;
        let kept_indexer_keys = if is_contiguous_prefix {
            let head_dim = rows.raw_indexer_keys.shape()[2];
            runtime.slice(
                &rows.raw_indexer_keys,
                &[0, 0, 0],
                &[1, kept_count, head_dim],
                &[1, 1, 1],
            )?
        } else {
            runtime.take_axis(&rows.raw_indexer_keys, kept_row_indices, 1)?
        };
        let layer_state = self.ensure_indexer_layer_state(
            indexer_state,
            kept_indexer_keys.dtype(),
            architecture,
        )?;
        self.fold_new_indexer_keys(
            layer_state,
            &kept_indexer_keys,
            indexer,
            context_offset,
            architecture,
            SparseAttentionIndexerForwardOptions::plain(rows.layer_index),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_tree_masked_attention(
        &self,
        rotated_queries: &MlxArray,
        (active_keys, active_values): (&MlxArray, &MlxArray),
        key_value_state: &FullAttentionKeyValueState,
        raw_indexer_queries: &MlxArray,
        raw_indexer_keys: &MlxArray,
        layer_state: &IndexerLayerState,
        indexer: &SparseAttentionIndexerWeights,
        is_linear_chain: bool,
        context_offset: i32,
        tree: &TreeRowInputs,
        geometry: &TreeSparseBlockGeometry,
        attention_scale: f32,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let rotated_indexer_queries = self.apply_target_rope_single(
            raw_indexer_queries,
            Some(&tree.positions),
            self.config.rotary_dimension() as i32,
            0,
        )?;
        let kept_block_count = architecture.indexer_selected_block_count() as i32;
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        let kept_blocks = if let Some(pruned_blocks) = self.try_tree_branch_and_bound_kept_blocks(
            &rotated_indexer_queries,
            raw_indexer_keys,
            layer_state,
            indexer,
            is_linear_chain,
            geometry,
            kept_block_count,
            architecture,
        )? {
            pruned_blocks
        } else {
            let all_scores = self.tree_indexer_block_scores(
                &rotated_indexer_queries,
                raw_indexer_keys,
                layer_state,
                indexer,
                is_linear_chain,
                geometry,
                architecture,
            )?;
            self.select_topk_blocks_from_scores(&all_scores, kept_block_count)?
        };
        if is_linear_chain
            && let Some(attended) = self.try_in_place_linear_sparse_tree_attention(
                rotated_queries,
                key_value_state,
                &kept_blocks,
                context_offset,
                geometry,
                kept_block_count,
                compress_ratio,
                attention_scale,
            )?
        {
            return Ok(attended);
        }
        let mask =
            self.build_sparse_tree_mask(&kept_blocks, geometry, kept_block_count, compress_ratio)?;
        let (unpacked_keys, unpacked_values) = self.decode_kv_tensors_if_quantized(
            active_keys,
            active_values,
            rotated_queries.dtype(),
            rotated_queries.shape()[3],
        )?;
        Ok(runtime.masked_scaled_dot_product_attention(
            rotated_queries,
            &unpacked_keys,
            &unpacked_values,
            attention_scale,
            &mask,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_in_place_linear_sparse_tree_attention(
        &self,
        rotated_queries: &MlxArray,
        key_value_state: &FullAttentionKeyValueState,
        kept_blocks: &MlxArray,
        context_offset: i32,
        geometry: &TreeSparseBlockGeometry,
        kept_block_count: i32,
        compress_ratio: i32,
        attention_scale: f32,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let min_complete_blocks = geometry
            .complete_blocks_per_row
            .iter()
            .copied()
            .min()
            .unwrap_or(0);
        if min_complete_blocks <= kept_block_count
            || !super::sparse_attention_kernels::should_use_in_place_sparse_attention(
                geometry.row_count,
                context_offset + geometry.row_count,
                kept_block_count,
                compress_ratio,
                false,
            )
        {
            return Ok(None);
        }
        let (Some(key_slab), Some(value_slab)) =
            (key_value_state.keys_state(), key_value_state.values_state())
        else {
            return Ok(None);
        };
        let runtime = &self.runtime;
        let query_ends: Vec<i32> = (0..geometry.row_count)
            .map(|row| context_offset + row + 1)
            .collect();
        let query_ends_array = runtime.array_from_i32(&query_ends, &[geometry.row_count])?;
        let complete_counts_array =
            runtime.array_from_i32(&geometry.complete_blocks_per_row, &[geometry.row_count])?;
        self.run_in_place_sparse_block_sdpa(
            rotated_queries,
            (key_slab, value_slab),
            kept_blocks,
            &query_ends_array,
            &complete_counts_array,
            compress_ratio,
            attention_scale,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn tree_indexer_block_scores(
        &self,
        rotated_indexer_queries: &MlxArray,
        raw_indexer_keys: &MlxArray,
        layer_state: &IndexerLayerState,
        indexer: &SparseAttentionIndexerWeights,
        is_linear_chain: bool,
        geometry: &TreeSparseBlockGeometry,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let past_block_keys = layer_state.block_keys.used(runtime)?;
        let indexer_queries = IndexerQueries {
            rotated: rotated_indexer_queries.retain()?,
            past_token_count: 0,
            token_count: geometry.row_count,
        };
        if geometry.max_extra_blocks > 0 && is_linear_chain {
            // Every row of a linear causal chain shares one sequential prefix
            // `[tail_prefix, raw_indexer_keys]`. Folding the 1..2 newly
            // completed blocks once and scoring `[past_block_keys, extra_blocks]`
            // in one `indexer_block_scores_direct` launch with per-row
            // `complete_blocks_per_row` masking avoids ~320 composed float32
            // GPU launches per verify round past the 2,048-token budget.
            return self.linear_chain_indexer_block_scores(
                &indexer_queries,
                &past_block_keys,
                raw_indexer_keys,
                layer_state,
                indexer,
                geometry,
                architecture,
            );
        }
        let past_complete_counts = runtime.array_from_i32(
            &vec![geometry.past_complete_blocks; geometry.row_count as usize],
            &[geometry.row_count],
        )?;
        let past_scores = self.masked_block_scores(
            &indexer_queries,
            &SubBlockIndexerKeys {
                block_keys: &past_block_keys,
                block_keys_f32_transposed: None,
                superblock_centroids: None,
                superblock_radii: None,
            },
            &past_complete_counts,
            architecture,
        )?;
        if geometry.max_extra_blocks == 0 {
            return Ok(past_scores);
        }
        self.append_extra_tree_block_scores(
            &past_scores,
            rotated_indexer_queries,
            raw_indexer_keys,
            layer_state,
            indexer,
            geometry,
            architecture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_chain_indexer_block_scores(
        &self,
        indexer_queries: &IndexerQueries,
        past_block_keys: &MlxArray,
        raw_indexer_keys: &MlxArray,
        layer_state: &IndexerLayerState,
        indexer: &SparseAttentionIndexerWeights,
        geometry: &TreeSparseBlockGeometry,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let extra_block_keys = self.fold_linear_chain_extra_block_keys(
            raw_indexer_keys,
            layer_state,
            indexer,
            geometry,
            architecture,
        )?;
        let combined_block_keys =
            runtime.concatenate_axis(&[past_block_keys, &extra_block_keys], 2)?;
        let complete_counts =
            runtime.array_from_i32(&geometry.complete_blocks_per_row, &[geometry.row_count])?;
        self.masked_block_scores(
            indexer_queries,
            &SubBlockIndexerKeys {
                block_keys: &combined_block_keys,
                block_keys_f32_transposed: None,
                superblock_centroids: None,
                superblock_radii: None,
            },
            &complete_counts,
            architecture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_tree_branch_and_bound_kept_blocks(
        &self,
        rotated_indexer_queries: &MlxArray,
        raw_indexer_keys: &MlxArray,
        layer_state: &IndexerLayerState,
        indexer: &SparseAttentionIndexerWeights,
        is_linear_chain: bool,
        geometry: &TreeSparseBlockGeometry,
        kept_block_count: i32,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        if geometry.past_complete_blocks
            <= super::sparse_attention_superblocks::QSA_BRANCH_AND_BOUND_MIN_COMPLETE_BLOCKS
            || (geometry.max_extra_blocks > 0 && !is_linear_chain)
        {
            return Ok(None);
        }
        use crate::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt as _;
        let (Some(pyramid), Some(sparse_kernels)) = (
            layer_state.superblock_pyramid.as_ref(),
            self.sparse_attention_kernels(),
        ) else {
            return Ok(None);
        };
        let runtime = &self.runtime;
        let past_block_keys = layer_state.block_keys.used(runtime)?;
        let combined_block_keys = if geometry.max_extra_blocks == 0 {
            past_block_keys
        } else {
            let extra_block_keys = self.fold_linear_chain_extra_block_keys(
                raw_indexer_keys,
                layer_state,
                indexer,
                geometry,
                architecture,
            )?;
            runtime.concatenate_axis(&[&past_block_keys, &extra_block_keys], 2)?
        };
        let centroids = pyramid.centroids.used(runtime)?;
        let radii = pyramid.radii.used(runtime)?;
        let complete_counts =
            runtime.array_from_i32(&geometry.complete_blocks_per_row, &[geometry.row_count])?;
        let block_count = combined_block_keys.shape()[2];
        Ok(sparse_kernels.branch_and_bound.select_topk_blocks(
            runtime,
            &super::sparse_attention_branch_and_bound::QsaBranchAndBoundInputs {
                queries: rotated_indexer_queries,
                block_keys: &combined_block_keys,
                superblock_centroids: &centroids,
                superblock_radii: &radii,
                complete_counts: &complete_counts,
                block_count,
                kept_block_count,
                inverse_sqrt_head_dimension: (architecture.indexer_head_dimension as f32)
                    .sqrt()
                    .recip(),
            },
        )?)
    }

    fn fold_linear_chain_extra_block_keys(
        &self,
        raw_indexer_keys: &MlxArray,
        layer_state: &IndexerLayerState,
        indexer: &SparseAttentionIndexerWeights,
        geometry: &TreeSparseBlockGeometry,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        let head_dimension = architecture.indexer_head_dimension as i32;
        let source_keys = self.extra_tree_block_source_keys(
            raw_indexer_keys,
            layer_state,
            geometry,
            architecture,
        )?;
        let consumed_tokens = geometry.max_extra_blocks * compress_ratio;
        let complete_block_tokens = if source_keys.shape()[1] == consumed_tokens {
            source_keys
        } else {
            runtime.slice(
                &source_keys,
                &[0, 0, 0],
                &[1, consumed_tokens, head_dimension],
                &[1, 1, 1],
            )?
        };
        self.rotated_block_keys_from_raw(
            &complete_block_tokens,
            indexer,
            geometry.past_complete_blocks,
            geometry.past_complete_blocks + geometry.max_extra_blocks,
            architecture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn append_extra_tree_block_scores(
        &self,
        past_scores: &MlxArray,
        rotated_indexer_queries: &MlxArray,
        raw_indexer_keys: &MlxArray,
        layer_state: &IndexerLayerState,
        indexer: &SparseAttentionIndexerWeights,
        geometry: &TreeSparseBlockGeometry,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let source_keys = self.extra_tree_block_source_keys(
            raw_indexer_keys,
            layer_state,
            geometry,
            architecture,
        )?;
        let queries_f32 = runtime.astype(rotated_indexer_queries, MlxDtype::Float32)?;
        let zero_f32 = runtime.array_from_f32(&[0.0], &[])?;
        let negative_infinity = runtime.array_from_f32(&[f32::NEG_INFINITY], &[1])?;
        let mut block_score_columns: Vec<MlxArray> =
            Vec::with_capacity(1 + geometry.max_extra_blocks as usize);
        block_score_columns.push(past_scores.retain()?);
        for slot in 0..geometry.max_extra_blocks {
            block_score_columns.push(self.score_one_extra_tree_block_slot(
                &source_keys,
                &queries_f32,
                (&zero_f32, &negative_infinity),
                slot,
                indexer,
                geometry,
                architecture,
            )?);
        }
        let block_score_column_references: Vec<&MlxArray> = block_score_columns.iter().collect();
        Ok(runtime.concatenate_axis(&block_score_column_references, -1)?)
    }

    fn extra_tree_block_source_keys(
        &self,
        raw_indexer_keys: &MlxArray,
        layer_state: &IndexerLayerState,
        geometry: &TreeSparseBlockGeometry,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        if geometry.past_tail_len == 0 {
            return Ok(raw_indexer_keys.retain()?);
        }
        let head_dimension = architecture.indexer_head_dimension as i32;
        let tail_prefix = self.runtime.slice(
            &layer_state.tail_keys,
            &[0, 0, 0],
            &[1, geometry.past_tail_len, head_dimension],
            &[1, 1, 1],
        )?;
        Ok(self
            .runtime
            .concatenate_axis(&[&tail_prefix, raw_indexer_keys], 1)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn score_one_extra_tree_block_slot(
        &self,
        source_keys: &MlxArray,
        queries_f32: &MlxArray,
        (zero_f32, negative_infinity): (&MlxArray, &MlxArray),
        slot: i32,
        indexer: &SparseAttentionIndexerWeights,
        geometry: &TreeSparseBlockGeometry,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let inverse_sqrt_head_dimension =
            (architecture.indexer_head_dimension as f32).sqrt().recip();
        let block_key = self.fold_extra_tree_block_slot(
            source_keys,
            &geometry.extra_block_source_indices[slot as usize],
            geometry.past_complete_blocks + slot,
            geometry.row_count,
            indexer,
            architecture,
        )?;
        let block_key_f32 = runtime.astype(&block_key, MlxDtype::Float32)?;
        let per_head_products =
            runtime.sum_axis(&runtime.multiply(queries_f32, &block_key_f32)?, -1, false)?;
        let relu_sum =
            runtime.sum_axis(&runtime.maximum(&per_head_products, zero_f32)?, 1, false)?;
        let scaled = runtime.multiply_scalar(&relu_sum, inverse_sqrt_head_dimension)?;
        let valid_flags: Vec<i32> = geometry
            .extra_blocks_per_row
            .iter()
            .map(|&extra| i32::from(slot < extra))
            .collect();
        let valid_mask = runtime.greater(
            &runtime.array_from_i32(&valid_flags, &[1, geometry.row_count])?,
            &runtime.array_from_i32(&[0], &[1, 1])?,
        )?;
        let masked = runtime.where_select(&valid_mask, &scaled, negative_infinity)?;
        Ok(runtime.expand_dims(&masked, -1)?)
    }

    fn fold_extra_tree_block_slot(
        &self,
        source_keys: &MlxArray,
        slot_indices: &[i32],
        block_index: i32,
        row_count: i32,
        indexer: &SparseAttentionIndexerWeights,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        let index_array = runtime.array_from_i32(slot_indices, &[slot_indices.len() as i32])?;
        let gathered = runtime.take_axis(source_keys, &index_array, 1)?;
        let block_positions = runtime.array_from_i32(
            &vec![block_index * compress_ratio; row_count as usize],
            &[row_count],
        )?;
        self.mean_normalize_and_rotate_indexer_blocks(
            &gathered,
            row_count,
            &block_positions,
            indexer,
            architecture,
        )
    }
}
