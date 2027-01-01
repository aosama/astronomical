//! Eager block folding for Qwen4 / Flash-Next sparse-attention indexer keys
//! (issue #3076).
//!
//! Each full-attention layer folds completed `compress_ratio`-token blocks
//! directly into normalized, rotated `block_keys` and keeps only the
//! `0..compress_ratio` uncompleted tail tokens in fixed-shape `tail_keys`.
//! This trims live indexer memory by 5x (`320 -> 64 B/token/layer`) while
//! keeping `tail_keys` fixed-shape via in-place `slice_update` so decode adds
//! zero per-token `mlx_buffer_cache` churn.

use mlx_bridge::{MlxArray, MlxDtype};
use text_generation::AstroSsdPromptCacheBoundaryCheckpointCollector;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::configuration::Qwen4ExpArchitecture;

use super::super::layer_weights::SparseAttentionIndexerWeights;
use super::super::persistence::QWEN4_INDEXER_TAIL_KEYS_ROLE;
use super::super::request_state::IndexerLayerState;
use super::sparse_attention::SparseAttentionIndexerForwardOptions;

impl crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef<'_> {
    pub(super) fn ensure_indexer_layer_state<'state>(
        &self,
        indexer_state: &'state mut Option<IndexerLayerState>,
        dtype: MlxDtype,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<&'state mut IndexerLayerState, TextExecutionError> {
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        let head_dimension = architecture.indexer_head_dimension as i32;
        let layer_state = match indexer_state.take() {
            Some(existing_state) => existing_state,
            None => IndexerLayerState::empty(&self.runtime, compress_ratio, head_dimension, dtype)?,
        };
        Ok(indexer_state.insert(layer_state))
    }

    fn reshaped_indexer_query_key_projection(
        &self,
        block_input: &MlxArray,
        precomputed_indexer_qk: Option<&MlxArray>,
        indexer: &SparseAttentionIndexerWeights,
        target_shape: &[i32],
    ) -> Result<MlxArray, TextExecutionError> {
        match precomputed_indexer_qk {
            Some(precomputed) => Ok(self.runtime.reshape(precomputed, target_shape)?),
            None => {
                let raw = self.quantized_linear(block_input, &indexer.query_key_projection)?;
                Ok(self.runtime.reshape(&raw, target_shape)?)
            }
        }
    }

    /// Normalized queries `[1, heads, tokens, d]` and raw keys `[1, tokens, d]`.
    pub(super) fn indexer_projections(
        &self,
        block_input: &MlxArray,
        precomputed_indexer_qk: Option<&MlxArray>,
        indexer: &SparseAttentionIndexerWeights,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let runtime = &self.runtime;
        let token_count = block_input.shape()[1];
        let head_count = architecture.indexer_query_head_count as i32;
        let head_dimension = architecture.indexer_head_dimension as i32;
        let projected = self.reshaped_indexer_query_key_projection(
            block_input,
            precomputed_indexer_qk,
            indexer,
            &[1, token_count, head_count + 1, head_dimension],
        )?;
        let raw_queries = runtime.slice(
            &projected,
            &[0, 0, 0, 0],
            &[1, token_count, head_count, head_dimension],
            &[1, 1, 1, 1],
        )?;
        let raw_keys = runtime.slice(
            &projected,
            &[0, 0, head_count, 0],
            &[1, token_count, head_count + 1, head_dimension],
            &[1, 1, 1, 1],
        )?;
        let queries = self.grouped_rms_norm_or_composed(
            &raw_queries,
            &indexer.query_norm_scale,
            head_dimension,
            f32::from_bits(self.config.rms_norm_epsilon_bits()),
        )?;
        Ok((
            runtime.transpose_axes(&queries, &[0, 2, 1, 3])?,
            runtime.reshape(&raw_keys, &[1, token_count, head_dimension])?,
        ))
    }

    /// Raw unrotated indexer keys `[1, tokens, d]` without computing or
    /// normalizing indexer queries (used by causal-budget tree verification).
    pub(super) fn raw_indexer_keys_only(
        &self,
        block_input: &MlxArray,
        precomputed_indexer_qk: Option<&MlxArray>,
        indexer: &SparseAttentionIndexerWeights,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let token_count = block_input.shape()[1];
        let head_count = architecture.indexer_query_head_count as i32;
        let head_dimension = architecture.indexer_head_dimension as i32;
        let projected = self.reshaped_indexer_query_key_projection(
            block_input,
            precomputed_indexer_qk,
            indexer,
            &[1, token_count, head_count + 1, head_dimension],
        )?;
        let raw_keys = self.runtime.slice(
            &projected,
            &[0, 0, head_count, 0],
            &[1, token_count, head_count + 1, head_dimension],
            &[1, 1, 1, 1],
        )?;
        Ok(self
            .runtime
            .reshape(&raw_keys, &[1, token_count, head_dimension])?)
    }

    /// Appends `new_keys` (`[1, tokens, d]`), eagerly folding every newly
    /// completed `compress_ratio`-token block into `block_keys` and keeping
    /// only the `0..compress_ratio` unfinished tail tokens in `tail_keys`.
    pub(super) fn fold_new_indexer_keys(
        &self,
        layer_state: &mut IndexerLayerState,
        new_keys: &MlxArray,
        indexer: &SparseAttentionIndexerWeights,
        past_token_count: i32,
        architecture: &Qwen4ExpArchitecture,
        forward_options: SparseAttentionIndexerForwardOptions<'_>,
    ) -> Result<(), TextExecutionError> {
        let token_count = new_keys.shape()[1];
        let head_dimension = architecture.indexer_head_dimension as i32;
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        let tail_before = layer_state.tail_token_count;
        let total_pending = tail_before + token_count;
        let captures_boundaries = forward_options
            .boundary_checkpoint_collector
            .as_ref()
            .is_some_and(|collector| collector.captures_family_boundaries());

        // Fast path for single-token / short decode steps that do not complete
        // a block and need neither rewind retention nor boundary capture:
        // update the fixed-shape tail buffer in place with zero extra buffers.
        if total_pending < compress_ratio
            && !forward_options.retain_tail_for_rewind
            && !captures_boundaries
        {
            layer_state.tail_keys = self.runtime.slice_update(
                &layer_state.tail_keys,
                new_keys,
                &[0, tail_before, 0],
                &[1, total_pending, head_dimension],
                &[1, 1, 1],
            )?;
            layer_state.tail_token_count = total_pending;
            layer_state.total_token_count += token_count;
            layer_state.last_drafted_tail_window = None;
            return Ok(());
        }

        let combined_raw_keys = self.combine_tail_and_new_keys(
            &layer_state.tail_keys,
            tail_before,
            new_keys,
            compress_ratio,
            head_dimension,
        )?;
        if let Some(collector) = forward_options.boundary_checkpoint_collector
            && collector.captures_family_boundaries()
        {
            self.record_indexer_tail_boundary_checkpoints(
                &combined_raw_keys,
                past_token_count,
                compress_ratio,
                head_dimension,
                forward_options.layer_index,
                collector,
            )?;
        }
        self.append_folded_blocks_and_tail(
            layer_state,
            &combined_raw_keys,
            total_pending,
            token_count,
            indexer,
            architecture,
        )?;
        layer_state.last_drafted_tail_window = if forward_options.retain_tail_for_rewind {
            Some(combined_raw_keys)
        } else {
            None
        };
        Ok(())
    }

    /// Folds the complete `compress_ratio`-token blocks out of
    /// `combined_raw_keys` into `layer_state.block_keys` and writes the
    /// remaining `0..compress_ratio` tail tokens into `layer_state.tail_keys`.
    fn append_folded_blocks_and_tail(
        &self,
        layer_state: &mut IndexerLayerState,
        combined_raw_keys: &MlxArray,
        total_pending: i32,
        token_count: i32,
        indexer: &SparseAttentionIndexerWeights,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<(), TextExecutionError> {
        let runtime = &self.runtime;
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        let head_dimension = architecture.indexer_head_dimension as i32;
        let new_complete_blocks = total_pending / compress_ratio;
        let consumed_tokens = new_complete_blocks * compress_ratio;
        let remaining_tail = total_pending - consumed_tokens;
        if new_complete_blocks > 0 {
            let first_new_block = layer_state.block_keys.used_rows();
            let complete_block_tokens = if consumed_tokens == total_pending {
                combined_raw_keys.retain()?
            } else {
                runtime.slice(
                    combined_raw_keys,
                    &[0, 0, 0],
                    &[1, consumed_tokens, head_dimension],
                    &[1, 1, 1],
                )?
            };
            let new_block_keys = self.rotated_block_keys_from_raw(
                &complete_block_tokens,
                indexer,
                first_new_block,
                first_new_block + new_complete_blocks,
                architecture,
            )?;
            layer_state.block_keys.append(runtime, &new_block_keys)?;
            super::sparse_attention_superblocks::sync_indexer_superblock_pyramid(
                runtime,
                layer_state,
            )?;
        }
        if remaining_tail > 0 {
            let tail_slice = if consumed_tokens == 0 && remaining_tail == total_pending {
                combined_raw_keys.retain()?
            } else {
                runtime.slice(
                    combined_raw_keys,
                    &[0, consumed_tokens, 0],
                    &[1, total_pending, head_dimension],
                    &[1, 1, 1],
                )?
            };
            layer_state.tail_keys = runtime.slice_update(
                &layer_state.tail_keys,
                &tail_slice,
                &[0, 0, 0],
                &[1, remaining_tail, head_dimension],
                &[1, 1, 1],
            )?;
        }
        layer_state.tail_token_count = remaining_tail;
        layer_state.total_token_count += token_count;
        Ok(())
    }

    /// Concatenates the valid `0..tail_before` prefix of `tail_keys` with
    /// `new_keys`, reusing an in-place `slice_update` when `tail_before +
    /// new_keys` fills the tail buffer exactly (every 4th single-token decode).
    fn combine_tail_and_new_keys(
        &self,
        tail_keys: &MlxArray,
        tail_before: i32,
        new_keys: &MlxArray,
        compress_ratio: i32,
        head_dimension: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        if tail_before == 0 {
            return Ok(new_keys.retain()?);
        }
        let token_count = new_keys.shape()[1];
        if tail_before + token_count == compress_ratio {
            return Ok(runtime.slice_update(
                tail_keys,
                new_keys,
                &[0, tail_before, 0],
                &[1, compress_ratio, head_dimension],
                &[1, 1, 1],
            )?);
        }
        let tail_prefix = runtime.slice(
            tail_keys,
            &[0, 0, 0],
            &[1, tail_before, head_dimension],
            &[1, 1, 1],
        )?;
        Ok(runtime.concatenate_axis(&[&tail_prefix, new_keys], 1)?)
    }

    /// Captures deterministic `[1, compress_ratio, d]` tail snapshots at every
    /// interior `astro_ssd_prompt_cache` boundary inside a prefill chunk.
    fn record_indexer_tail_boundary_checkpoints(
        &self,
        combined_raw_keys: &MlxArray,
        past_token_count: i32,
        compress_ratio: i32,
        head_dimension: i32,
        layer_index: usize,
        collector: &mut AstroSsdPromptCacheBoundaryCheckpointCollector,
    ) -> Result<(), TextExecutionError> {
        let runtime = &self.runtime;
        let dtype = combined_raw_keys.dtype();
        let blocks_before = past_token_count / compress_ratio;
        let positions = collector.completed_prefill_chunk_tokens();
        let mut boundary_tails = Vec::with_capacity(positions.len());
        for &boundary_tokens in positions {
            let total_at_boundary = past_token_count + boundary_tokens;
            let tail_at_boundary = total_at_boundary % compress_ratio;
            let boundary_tail = if tail_at_boundary == 0 {
                runtime.zeros(&[1, compress_ratio, head_dimension], dtype)?
            } else {
                let local_start =
                    (total_at_boundary - tail_at_boundary) - blocks_before * compress_ratio;
                let tail_prefix = runtime.slice(
                    combined_raw_keys,
                    &[0, local_start, 0],
                    &[1, local_start + tail_at_boundary, head_dimension],
                    &[1, 1, 1],
                )?;
                let zero_padding = runtime.zeros(
                    &[1, compress_ratio - tail_at_boundary, head_dimension],
                    dtype,
                )?;
                runtime.concatenate_axis(&[&tail_prefix, &zero_padding], 1)?
            };
            boundary_tails.push(boundary_tail);
        }
        collector.record_named_layer_tensors(
            layer_index,
            QWEN4_INDEXER_TAIL_KEYS_ROLE,
            boundary_tails,
        )?;
        Ok(())
    }

    /// Mean keys of `first_block..end_block` computed from their contiguous
    /// raw keys (`[1, (end_block - first_block) * compress_ratio, d]`),
    /// normalized and rotated to each block's first token: `[1, 1, blocks, d]`.
    pub(super) fn rotated_block_keys_from_raw(
        &self,
        complete_block_tokens: &MlxArray,
        indexer: &SparseAttentionIndexerWeights,
        first_block: i32,
        end_block: i32,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        let block_count = end_block - first_block;
        let block_positions = if (1
            ..=super::sparse_attention_kernels::SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS)
            .contains(&block_count)
        {
            let host_positions: Vec<i32> = (first_block..end_block)
                .map(|block_index| block_index.saturating_mul(compress_ratio))
                .collect();
            runtime.array_from_i32(&host_positions, &[block_count])?
        } else {
            runtime.astype(
                &runtime.multiply_scalar(
                    &runtime.arange_i32(first_block, end_block)?,
                    compress_ratio as f32,
                )?,
                MlxDtype::Int32,
            )?
        };
        self.mean_normalize_and_rotate_indexer_blocks(
            complete_block_tokens,
            block_count,
            &block_positions,
            indexer,
            architecture,
        )
    }

    /// Means `[1, block_count * compress_ratio, d]` raw indexer keys per block,
    /// applies the indexer key RMS norm, and rotates each block by `block_positions`.
    pub(super) fn mean_normalize_and_rotate_indexer_blocks(
        &self,
        complete_block_tokens: &MlxArray,
        block_count: i32,
        block_positions: &MlxArray,
        indexer: &SparseAttentionIndexerWeights,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        let head_dimension = architecture.indexer_head_dimension as i32;
        let grouped = runtime.reshape(
            &runtime.astype(complete_block_tokens, MlxDtype::Float32)?,
            &[1, block_count, compress_ratio, head_dimension],
        )?;
        let block_means = runtime.astype(
            &runtime.mean_axis(&grouped, 2, false)?,
            complete_block_tokens.dtype(),
        )?;
        let normalized = self.grouped_rms_norm_or_composed(
            &block_means,
            &indexer.key_norm_scale,
            head_dimension,
            f32::from_bits(self.config.rms_norm_epsilon_bits()),
        )?;
        self.apply_target_rope_single(
            &runtime.expand_dims(&normalized, 1)?,
            Some(block_positions),
            self.config.rotary_dimension() as i32,
            0,
        )
    }
}

pub(crate) fn composed_masked_block_scores(
    runtime: &runtime_integration::MlxRuntime,
    products: &MlxArray,
    complete_counts: &MlxArray,
    query_count: i32,
    block_count: i32,
    inverse_sqrt_head_dimension: f32,
) -> Result<MlxArray, TextExecutionError> {
    let zero = runtime.array_from_f32(&[0.0], &[])?;
    let summed = runtime.sum_axis(&runtime.maximum(products, &zero)?, 1, false)?;
    let scaled = runtime.multiply_scalar(&summed, inverse_sqrt_head_dimension)?;
    let valid_blocks = runtime.less(
        &runtime.reshape(&runtime.arange_i32(0, block_count)?, &[1, 1, block_count])?,
        &runtime.reshape(complete_counts, &[1, query_count, 1])?,
    )?;
    let negative_infinity = runtime.array_from_f32(&[f32::NEG_INFINITY], &[1])?;
    Ok(runtime.where_select(&valid_blocks, &scaled, &negative_infinity)?)
}
