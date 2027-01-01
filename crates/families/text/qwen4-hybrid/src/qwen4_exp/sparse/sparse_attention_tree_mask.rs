//! Boolean sparse attention mask assembly for branching draft trees in
//! Flash-Next Qwen Sparse Attention (QSA) layers.

use mlx_bridge::{MlxArray, MlxDtype};
use text_generation::execution_error::TextExecutionError;

use super::sparse_attention_tree_geometry::TreeSparseBlockGeometry;
use crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef;

impl Qwen4ModelRef<'_> {
    /// `[1, 1, row_count, context_offset + row_count]` boolean sparse tree mask.
    pub(super) fn build_sparse_tree_mask(
        &self,
        kept_blocks: &MlxArray,
        geometry: &TreeSparseBlockGeometry,
        kept_block_count: i32,
        compress_ratio: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let row_count = geometry.row_count;
        let (marked_blocks, complete_counts, spare_block_column) =
            self.build_marked_kept_block_table(kept_blocks, geometry)?;
        let past_token_mask =
            self.expand_past_kept_block_token_mask(&marked_blocks, geometry, compress_ratio)?;
        let suffix_column_count = geometry.past_tail_len + row_count;
        let gates = runtime.array_from_i32(
            &geometry.suffix_column_gate_blocks,
            &[1, row_count, suffix_column_count],
        )?;
        let suffix_mask =
            self.build_suffix_visibility_mask(&marked_blocks, &gates, &spare_block_column)?;
        let sparse_mask = runtime.concatenate_axis(&[&past_token_mask, &suffix_mask], -1)?;
        self.select_causal_or_sparse_tree_rows(
            &sparse_mask,
            &complete_counts,
            &gates,
            geometry,
            kept_block_count,
            compress_ratio,
        )
    }

    fn expand_past_kept_block_token_mask(
        &self,
        marked_blocks: &MlxArray,
        geometry: &TreeSparseBlockGeometry,
        compress_ratio: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let row_count = geometry.row_count;
        let past_block_mask = runtime.slice(
            marked_blocks,
            &[0, 0, 0],
            &[1, row_count, geometry.past_complete_blocks],
            &[1, 1, 1],
        )?;
        Ok(runtime.reshape(
            &runtime.broadcast_to(
                &runtime.expand_dims(&past_block_mask, -1)?,
                &[1, row_count, geometry.past_complete_blocks, compress_ratio],
            )?,
            &[1, row_count, geometry.past_complete_blocks * compress_ratio],
        )?)
    }

    fn select_causal_or_sparse_tree_rows(
        &self,
        sparse_mask: &MlxArray,
        complete_counts: &MlxArray,
        gates: &MlxArray,
        geometry: &TreeSparseBlockGeometry,
        kept_block_count: i32,
        compress_ratio: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let within_budget = runtime.less_equal(
            complete_counts,
            &runtime.array_from_i32(&[kept_block_count], &[1, 1, 1])?,
        )?;
        let all_past_true = runtime.ones(
            &[
                1,
                geometry.row_count,
                geometry.past_complete_blocks * compress_ratio,
            ],
            MlxDtype::Bool,
        )?;
        let ancestor_suffix_visible =
            runtime.not_equal(gates, &runtime.array_from_i32(&[-2], &[1, 1, 1])?)?;
        let full_causal_tree_mask =
            runtime.concatenate_axis(&[&all_past_true, &ancestor_suffix_visible], -1)?;
        let combined = runtime.where_select(&within_budget, &full_causal_tree_mask, sparse_mask)?;
        Ok(runtime.expand_dims(&combined, 1)?)
    }

    fn build_marked_kept_block_table(
        &self,
        kept_blocks: &MlxArray,
        geometry: &TreeSparseBlockGeometry,
    ) -> Result<(MlxArray, MlxArray, MlxArray), TextExecutionError> {
        let runtime = &self.runtime;
        let row_count = geometry.row_count;
        let all_blocks = geometry.past_complete_blocks + geometry.max_extra_blocks;
        let kept_block_indices = runtime.astype(kept_blocks, MlxDtype::Int32)?;
        let complete_counts =
            runtime.array_from_i32(&geometry.complete_blocks_per_row, &[1, row_count, 1])?;
        let block_valid = runtime.less(&kept_block_indices, &complete_counts)?;
        let spare_block_column = runtime.array_from_i32(&[all_blocks], &[1, 1, 1])?;
        let safe_indices =
            runtime.where_select(&block_valid, &kept_block_indices, &spare_block_column)?;
        let empty = runtime.zeros(&[1, row_count, all_blocks + 1], MlxDtype::Bool)?;
        let marked_blocks = runtime.put_along_axis(&empty, &safe_indices, &block_valid, -1)?;
        Ok((marked_blocks, complete_counts, spare_block_column))
    }

    fn build_suffix_visibility_mask(
        &self,
        marked_blocks: &MlxArray,
        gates: &MlxArray,
        spare_block_column: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let always_visible = runtime.equal(gates, &runtime.array_from_i32(&[-1], &[1, 1, 1])?)?;
        let is_block_gated =
            runtime.greater_equal(gates, &runtime.array_from_i32(&[0], &[1, 1, 1])?)?;
        let clamped_gate_block_indices =
            runtime.where_select(&is_block_gated, gates, spare_block_column)?;
        let block_gated_hit =
            runtime.take_along_axis(marked_blocks, &clamped_gate_block_indices, -1)?;
        Ok(runtime.logical_or(
            &always_visible,
            &runtime.logical_and(&is_block_gated, &block_gated_hit)?,
        )?)
    }
}
