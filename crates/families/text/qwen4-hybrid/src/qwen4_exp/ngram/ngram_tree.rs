//! Branching draft-tree forward and commit for Flash-Next's PLE n-gram layer.
//!
//! Each tree row hashes against the request's n-gram context plus its own
//! ancestor chain, gathers its dilated convolution taps from the pre-round
//! window and its own ancestors, and leaves `Qwen4ExpRequestState` untouched
//! until `commit_tree_ngram_rows` advances context and window along the kept
//! chain.

use engine_core::speculative_decoding::tree_rows::TreeRows;
use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::configuration::Qwen4ExpArchitecture;

use super::super::layer_weights::NgramLayerWeights;
use super::super::request_state::Qwen4ExpRequestState;
use super::ngram_hashing::ancestor_row_chain;
use super::ngram_table::PendingNgramHostRead;
use crate::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt as _;

/// Per-tree n-gram state retained between verification and commit.
pub struct TreeNgramRows {
    /// `[1, rows, lanes * hidden]`: normalized gated values ready to append
    /// onto `ngram_convolution_window` for whichever chain is kept.
    pub normalized_gated_values: MlxArray,
    /// Token IDs for each tree row, indexed identically to `TreeRows`.
    pub token_ids: Vec<u32>,
}

/// Builds `[row_count * kernel_size]` indices into
/// `concat([prev_window (length window_length), tree_normalized (length row_count)], axis=1)`
/// so each tree row convolves over its own ancestor chain at stride `dilation`.
#[must_use]
pub(super) fn tree_dilated_convolution_tap_indices(
    parent_rows: &[Option<usize>],
    kernel_size: i32,
    dilation: i32,
) -> Vec<i32> {
    let window_length = (kernel_size - 1) * dilation;
    let mut tap_indices = Vec::with_capacity(parent_rows.len() * kernel_size as usize);
    for row_index in 0..parent_rows.len() {
        let ancestors = ancestor_row_chain(parent_rows, row_index);
        let depth = (ancestors.len() - 1) as i32;
        for tap_slot in 0..kernel_size {
            let lookback = (kernel_size - 1 - tap_slot) * dilation;
            let source_index = if lookback <= depth {
                window_length + ancestors[(depth - lookback) as usize] as i32
            } else {
                window_length - (lookback - depth)
            };
            tap_indices.push(source_index);
        }
    }
    tap_indices
}

impl crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef<'_> {
    /// Dispatches SSD/table n-gram reads asynchronously for `tree_rows` before
    /// layer 0 builds so NVMe I/O overlaps with earlier layers.
    pub fn issue_tree_ngram_prefetch(
        &self,
        tree_rows: &TreeRows,
        request_state: &Qwen4ExpRequestState,
        row_count: i32,
    ) -> Option<PendingNgramHostRead> {
        let ngram_table = self.ngram_table()?;
        let row_ids = ngram_table.hash_tables().row_ids_for_tree(
            &request_state.ngram_context,
            &tree_rows.token_ids,
            &tree_rows.parent_rows,
        );
        ngram_table.issue_rows_on_host(&row_ids, row_count).ok()
    }

    /// Adds Flash-Next's PLE n-gram contribution for every row of `tree_rows`
    /// without mutating `request_state`.
    pub fn add_tree_ngram_contribution(
        &self,
        lanes: &MlxArray,
        ngram_layer: &NgramLayerWeights,
        tree_rows: &TreeRows,
        request_state: &Qwen4ExpRequestState,
        architecture: &Qwen4ExpArchitecture,
        pending_read: Option<PendingNgramHostRead>,
    ) -> Result<(MlxArray, TreeNgramRows), TextExecutionError> {
        let row_count = lanes.shape()[1];
        let embeddings = self.scaled_tree_ngram_embeddings(
            ngram_layer,
            tree_rows,
            request_state,
            row_count,
            pending_read,
        )?;
        let gated_values =
            self.gated_ngram_values(lanes, &embeddings, ngram_layer, architecture)?;
        let (convolved, normalized_gated_values) = self.tree_ngram_convolution(
            &gated_values,
            ngram_layer,
            tree_rows,
            request_state,
            architecture,
        )?;
        let contribution = self.runtime.add(&gated_values, &convolved)?;
        let updated_lanes = self.runtime.add(lanes, &contribution)?;
        Ok((
            updated_lanes,
            TreeNgramRows {
                normalized_gated_values,
                token_ids: tree_rows.token_ids.clone(),
            },
        ))
    }

    /// Advances `request_state`'s n-gram context and dilated convolution window
    /// over `kept_rows` (anchor first).
    pub fn commit_tree_ngram_rows(
        &self,
        ngram_rows: TreeNgramRows,
        kept_rows: &[usize],
        kept_row_indices: &MlxArray,
        request_state: &mut Qwen4ExpRequestState,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<(), TextExecutionError> {
        let ngram_table = self.ngram_table_or_missing()?;
        let kept_token_ids: Vec<u32> = kept_rows
            .iter()
            .map(|&row| ngram_rows.token_ids[row])
            .collect();
        request_state.ngram_context = ngram_table
            .hash_tables()
            .next_context(&request_state.ngram_context, &kept_token_ids);

        let lane_width = ngram_rows.normalized_gated_values.shape()[2];
        let dilation = architecture.ngram_size as i32;
        let window_length = (architecture.ngram_convolution_kernel_size as i32 - 1) * dilation;
        let kept_normalized =
            if crate::qwen3_5_core::model::tree_layer_attention::is_contiguous_row_prefix(kept_rows)
            {
                let kept_count = i32::try_from(kept_rows.len()).map_err(|_| {
                    TextExecutionError::InvalidInput {
                        description: "kept row count exceeds the MLX int32 range",
                    }
                })?;
                self.runtime.slice(
                    &ngram_rows.normalized_gated_values,
                    &[0, 0, 0],
                    &[1, kept_count, lane_width],
                    &[1, 1, 1],
                )?
            } else {
                self.runtime
                    .take_axis(&ngram_rows.normalized_gated_values, kept_row_indices, 1)?
            };
        let (_, next_window) = self.slide_ngram_convolution_window(
            request_state.ngram_convolution_window.take(),
            &kept_normalized,
            window_length,
            lane_width,
        )?;
        request_state.ngram_convolution_window = Some(next_window);
        request_state.last_drafted_convolution_input = None;
        Ok(())
    }

    fn scaled_tree_ngram_embeddings(
        &self,
        ngram_layer: &NgramLayerWeights,
        tree_rows: &TreeRows,
        request_state: &Qwen4ExpRequestState,
        row_count: i32,
        pending_read: Option<PendingNgramHostRead>,
    ) -> Result<MlxArray, TextExecutionError> {
        let ngram_table = self.ngram_table_or_missing()?;
        let embeddings = if let Some(pending) = pending_read
            && pending.token_count == row_count
        {
            let prepared = ngram_table.finish_rows_on_host(pending)?;
            ngram_table.upload_prepared_rows(&self.runtime, &prepared)?
        } else {
            let row_ids = ngram_table.hash_tables().row_ids_for_tree(
                &request_state.ngram_context,
                &tree_rows.token_ids,
                &tree_rows.parent_rows,
            );
            ngram_table.gather_rows(&self.runtime, &row_ids, row_count)?
        };
        self.apply_ngram_embedding_weight_scale(embeddings, ngram_layer)
    }

    fn tree_ngram_convolution(
        &self,
        gated_values: &MlxArray,
        ngram_layer: &NgramLayerWeights,
        tree_rows: &TreeRows,
        request_state: &Qwen4ExpRequestState,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let runtime = &self.runtime;
        let row_count = gated_values.shape()[1];
        let lane_width = gated_values.shape()[2];
        let kernel_size = architecture.ngram_convolution_kernel_size as i32;
        let dilation = architecture.ngram_size as i32;
        let window_length = (kernel_size - 1) * dilation;
        let normalized = self.normalize_ngram_gated_values(gated_values, ngram_layer)?;
        let previous_window = match request_state.ngram_convolution_window.as_ref() {
            Some(window) => window.retain()?,
            None => runtime.zeros(&[1, window_length, lane_width], normalized.dtype())?,
        };
        let window_and_tree_gated_values =
            runtime.concatenate_axis(&[&previous_window, &normalized], 1)?;
        let tap_indices =
            tree_dilated_convolution_tap_indices(&tree_rows.parent_rows, kernel_size, dilation);
        let tap_index_array = runtime.array_from_i32(&tap_indices, &[tap_indices.len() as i32])?;
        let per_row_convolution_taps = runtime.reshape(
            &runtime.take_axis(&window_and_tree_gated_values, &tap_index_array, 1)?,
            &[row_count, kernel_size, lane_width],
        )?;
        let convolution_weight = runtime.astype(
            &ngram_layer.convolution_weight,
            per_row_convolution_taps.dtype(),
        )?;
        let convolved = runtime.conv1d(
            &per_row_convolution_taps,
            &convolution_weight,
            1,
            0,
            1,
            lane_width,
        )?;
        let activated = runtime.silu(&convolved)?;
        Ok((
            runtime.reshape(&activated, &[1, row_count, lane_width])?,
            normalized,
        ))
    }
}

#[cfg(test)]
#[path = "ngram_tree_tests.rs"]
mod ngram_tree_tests;
