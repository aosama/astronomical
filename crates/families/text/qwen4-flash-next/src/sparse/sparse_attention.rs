//! Qwen Sparse Attention: which past tokens a full-attention query reads
//! once the context outgrows the indexer's budget.
//!
//! The indexer keeps one small key per token. Every `compress_ratio` keys
//! are averaged into a block key; each query scores every complete block
//! (`sum over heads of relu(q·k) / sqrt(d)`) and keeps the best
//! `budget / compress_ratio` blocks, plus the tokens of its own unfinished
//! block. Until a query has more complete blocks than it may keep, it reads
//! every past token, so below the budget this is ordinary causal attention
//! and the Qwen 3.5 attention path serves it unchanged. The reference is
//! `Qwen4ExpQSAIndexer` (`select_from_projected` and `build_mask`).
//!
//! Queries whose complete-block count stays within the indexer budget run
//! MLX's native causal SDPA directly. Queries past the budget run in 512-token
//! sub-blocks on the dense masked fallback (and up to 2,048-token sub-blocks
//! when in-place sparse prefill SDPA is active within the indexer products
//! budget) using fused Metal kernels for indexer block scoring, parallel-SIMD
//! radix-select top-K (`astro_family_qwen4_flash_next_topk_block_indices`), in-place
//! block-indexed sparse GQA SDPA (`astro_family_qwen4_flash_next_sparse_block_sdpa` for
//! `Q <= 16` and `astro_family_qwen4_flash_next_sparse_block_sdpa_prefill` for `Q > 16`
//! past the crossover), and threadgroup-bitset mask construction below the
//! crossover, with a composed MLX fallback if any kernel proof declines.

use mlx_bridge::{MlxArray, MlxDtype};
use text_generation::AstroSsdPromptCacheBoundaryCheckpointCollector;
use text_generation::execution_error::TextExecutionError;

use crate::astro_decoder_state_cache::FullAttentionKeyValueState;
use qwen_model_core::configuration::Qwen4ExpArchitecture;
use qwen_model_core::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights;

use super::super::layer_weights::SparseAttentionIndexerWeights;
use super::super::request_state::IndexerLayerState;
use super::sparse_attention_kernels::INDEXER_DIRECT_MAX_QUERY_ROWS;
use super::sparse_attention_sub_blocks::{
    SparseAttentionForwardContext, SparseAttentionPlan, causal_prefix_query_count,
};
use crate::accelerators::FlashNextModelAcceleratorsExt as _;

/// Optional per-forward hooks for sparse-attention indexer state maintenance:
/// retaining the raw tail window for drafted verification rewind and capturing
/// interior `astro_ssd_prompt_cache` boundary snapshots during multi-block
/// prefill.
pub struct SparseAttentionIndexerForwardOptions<'collector> {
    pub layer_index: usize,
    pub retain_tail_for_rewind: bool,
    pub boundary_checkpoint_collector:
        Option<&'collector mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
}

impl SparseAttentionIndexerForwardOptions<'_> {
    /// Default options for non-drafted forwards without boundary checkpointing
    /// (for example, MTP head steps).
    #[must_use]
    pub fn plain(layer_index: usize) -> Self {
        Self {
            layer_index,
            retain_tail_for_rewind: false,
            boundary_checkpoint_collector: None,
        }
    }
}

/// The forward's queries and their positions, as the indexer needs them.
pub(crate) struct IndexerQueries {
    /// `[1, query heads, tokens, head dimension]`, normalized and rotated.
    pub(crate) rotated: MlxArray,
    /// Position of each query's token, `past + i`.
    pub(crate) past_token_count: i32,
    pub(crate) token_count: i32,
}

/// Complete-block indexer keys for one sparse sub-block, optionally paired
/// with a layer-hoisted `[1, 1, D, B]` float32 transpose so multi-sub-block
/// prefill chunks avoid re-casting `block_keys` on every 512-token sub-block.
pub(crate) struct SubBlockIndexerKeys<'a> {
    pub(crate) block_keys: &'a MlxArray,
    pub(crate) block_keys_f32_transposed: Option<&'a MlxArray>,
    pub(crate) superblock_centroids: Option<&'a MlxArray>,
    pub(crate) superblock_radii: Option<&'a MlxArray>,
}

pub(crate) use super::sparse_attention_indexer_folding::composed_masked_block_scores;

impl crate::state::model_base_ext::Qwen4ModelRef<'_> {
    /// One Flash-Next / Qwen4 full-attention layer: native causal attention for
    /// queries within the indexer budget and sub-blocked masked attention for
    /// queries past the budget.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_sparse_full_attention(
        &self,
        block_input: &MlxArray,
        token_count: i32,
        rope_offset_tokens: i32,
        attention_weights: &Qwen3_5FullAttentionWeights,
        indexer: &SparseAttentionIndexerWeights,
        key_value_state: &mut FullAttentionKeyValueState,
        indexer_state: &mut Option<IndexerLayerState>,
        architecture: &Qwen4ExpArchitecture,
        forward_options: SparseAttentionIndexerForwardOptions<'_>,
    ) -> Result<MlxArray, TextExecutionError> {
        self.forward_sparse_full_attention_with_warmup(
            forward_options.layer_index,
            block_input,
            token_count,
            rope_offset_tokens,
            attention_weights,
            indexer,
            key_value_state,
            indexer_state,
            architecture,
            None,
            None,
            forward_options,
        )
    }

    /// One Flash-Next / Qwen4 full-attention layer with optional Design 2
    /// offloaded sparse KV session and prefill-tail Top-k warm-up tracking.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_sparse_full_attention_with_warmup(
        &self,
        layer_index: usize,
        block_input: &MlxArray,
        token_count: i32,
        rope_offset_tokens: i32,
        attention_weights: &Qwen3_5FullAttentionWeights,
        indexer: &SparseAttentionIndexerWeights,
        key_value_state: &mut FullAttentionKeyValueState,
        indexer_state: &mut Option<IndexerLayerState>,
        architecture: &Qwen4ExpArchitecture,
        offloaded_session: Option<
            &std::rc::Rc<
                std::cell::RefCell<super::super::sparse_kv_offload::OffloadedSparseKvSession>,
            >,
        >,
        prefill_tail_warmup: Option<&mut (
            super::super::sparse_kv_offload::PrefillTailWarmupTracker,
            u32,
        )>,
        forward_options: SparseAttentionIndexerForwardOptions<'_>,
    ) -> Result<MlxArray, TextExecutionError> {
        let retain_tail_for_rewind = forward_options.retain_tail_for_rewind;
        let (combined_qkv_and_indexer, precomputed_indexer_qk) =
            self.project_fused_qkv_and_indexer(block_input, attention_weights)?;
        let Some(sparse_plan) = self.prepare_sparse_attention_plan(
            block_input,
            precomputed_indexer_qk.as_ref(),
            indexer,
            indexer_state,
            rope_offset_tokens,
            architecture,
            forward_options,
        )?
        else {
            let inputs = self.rotated_attention_inputs_with_optional_combined(
                block_input,
                combined_qkv_and_indexer.as_ref(),
                token_count,
                rope_offset_tokens,
                attention_weights,
                None,
            )?;
            return self.forward_full_attention_from_rotated_for_layer(
                Some(layer_index),
                inputs,
                attention_weights,
                key_value_state,
            );
        };
        let forward_context = SparseAttentionForwardContext {
            layer_index,
            token_count,
            rope_offset_tokens,
            architecture,
        };
        let inputs = self.rotated_attention_inputs_with_optional_combined(
            block_input,
            combined_qkv_and_indexer.as_ref(),
            token_count,
            rope_offset_tokens,
            attention_weights,
            None,
        )?;
        let qkv = (
            &inputs.rotated_queries,
            &inputs.rotated_keys,
            &inputs.transposed_values,
        );
        let attended = if let Some(session_handle) = offloaded_session
            && session_handle
                .try_borrow()
                .ok()
                .is_some_and(|session| session.has_offloaded_layer(layer_index as u16))
        {
            self.execute_offloaded_sparse_full_attention(
                &forward_context,
                qkv,
                key_value_state,
                &sparse_plan,
                session_handle,
                retain_tail_for_rewind,
            )?
        } else {
            self.execute_split_sparse_full_attention(
                &forward_context,
                qkv,
                key_value_state,
                &sparse_plan,
                prefill_tail_warmup,
            )?
        };
        self.project_gated_sparse_attention_output(
            Some(layer_index),
            &attended,
            &inputs.output_gate,
            token_count,
            attention_weights,
        )
    }

    /// Eagerly folds completed indexer blocks into `block_keys`, keeps only
    /// the unfinished tail raw keys in fixed-shape `tail_keys`, and returns
    /// `None` when every query in this forward fits inside the indexer budget.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_sparse_attention_plan(
        &self,
        block_input: &MlxArray,
        precomputed_indexer_qk: Option<&MlxArray>,
        indexer: &SparseAttentionIndexerWeights,
        indexer_state: &mut Option<IndexerLayerState>,
        past_token_count: i32,
        architecture: &Qwen4ExpArchitecture,
        forward_options: SparseAttentionIndexerForwardOptions<'_>,
    ) -> Result<Option<SparseAttentionPlan>, TextExecutionError> {
        let token_count = block_input.shape()[1];
        let (queries, new_keys) =
            self.indexer_projections(block_input, precomputed_indexer_qk, indexer, architecture)?;
        let layer_state =
            self.ensure_indexer_layer_state(indexer_state, new_keys.dtype(), architecture)?;
        if layer_state.total_token_count != past_token_count {
            return Err(TextExecutionError::InvalidInput {
                description: "the indexer's keys do not cover the attention's context",
            });
        }
        self.fold_new_indexer_keys(
            layer_state,
            &new_keys,
            indexer,
            past_token_count,
            architecture,
            forward_options,
        )?;
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        let kept_block_count = architecture.indexer_selected_block_count() as i32;
        let complete_block_count = layer_state.block_keys.used_rows();
        if complete_block_count <= kept_block_count {
            return Ok(None);
        }
        let causal_query_count = causal_prefix_query_count(
            past_token_count,
            token_count,
            kept_block_count,
            compress_ratio,
        );
        let sparse_query_count = token_count - causal_query_count;
        let sparse_indexer_queries = self.rotate_sparse_indexer_queries(
            queries,
            causal_query_count,
            token_count,
            past_token_count,
        )?;
        let block_keys = layer_state.block_keys.used(&self.runtime)?;
        let prefill_bnb_min_blocks = self.sparse_attention_kernels().and_then(|k| {
            k.prefill_branch_and_bound
                .is_enabled()
                .then(|| k.prefill_branch_and_bound.min_complete_blocks())
        });
        let (superblock_centroids, superblock_radii) =
            super::sparse_attention_superblocks::superblock_views_above_crossover(
                &self.runtime,
                layer_state,
                complete_block_count,
                sparse_query_count,
                INDEXER_DIRECT_MAX_QUERY_ROWS,
                prefill_bnb_min_blocks,
            )?;
        let skips_f32_keys = superblock_centroids.is_some()
            || self.sparse_attention_kernels().is_some_and(|k| {
                k.prefill.can_score_indexer_blocks_prefill_nax(
                    &sparse_indexer_queries.rotated,
                    &block_keys,
                )
            });
        let block_keys_f32_transposed =
            if sparse_query_count > INDEXER_DIRECT_MAX_QUERY_ROWS && !skips_f32_keys {
                let block_keys_f32 = self.runtime.astype(&block_keys, MlxDtype::Float32)?;
                Some(
                    self.runtime
                        .transpose_axes(&block_keys_f32, &[0, 1, 3, 2])?,
                )
            } else {
                None
            };
        Ok(Some(SparseAttentionPlan {
            causal_query_count,
            sparse_indexer_queries,
            block_keys,
            block_keys_f32_transposed,
            superblock_centroids,
            superblock_radii,
        }))
    }

    /// Slices and rotates the queries past the causal budget.
    fn rotate_sparse_indexer_queries(
        &self,
        queries: MlxArray,
        causal_query_count: i32,
        token_count: i32,
        past_token_count: i32,
    ) -> Result<IndexerQueries, TextExecutionError> {
        let sparse_raw_queries = if causal_query_count > 0 {
            let head_count = queries.shape()[1];
            let head_dimension = queries.shape()[3];
            self.runtime.slice(
                &queries,
                &[0, 0, causal_query_count, 0],
                &[1, head_count, token_count, head_dimension],
                &[1, 1, 1, 1],
            )?
        } else {
            queries
        };
        let sparse_query_count = token_count - causal_query_count;
        Ok(IndexerQueries {
            rotated: self.apply_target_rope_single(
                &sparse_raw_queries,
                None,
                self.config.rotary_dimension() as i32,
                past_token_count + causal_query_count,
            )?,
            past_token_count: past_token_count + causal_query_count,
            token_count: sparse_query_count,
        })
    }

    /// Scores the blocks, keeps the best per query, and spreads the choice
    /// onto the token axis together with each query's unfinished block.
    pub(super) fn selected_token_mask(
        &self,
        queries: &IndexerQueries,
        indexer_keys: &SubBlockIndexerKeys<'_>,
        key_count: i32,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        let kept_block_count = architecture.indexer_selected_block_count() as i32;
        let (query_ends, complete_counts) =
            self.query_ends_and_complete_counts(queries, compress_ratio)?;
        let kept_blocks = self.highest_scoring_blocks(
            queries,
            indexer_keys,
            &complete_counts,
            kept_block_count,
            architecture,
        )?;
        if let Some(fused_mask) =
            self.fused_sparse_attention_mask(&kept_blocks, queries, key_count, compress_ratio)?
        {
            return Ok(fused_mask);
        }
        let selected_tokens = self.tokens_of_kept_blocks(
            &kept_blocks,
            &complete_counts,
            queries.token_count,
            key_count,
            compress_ratio,
        )?;
        self.sparse_or_causal_mask(
            &selected_tokens,
            &query_ends,
            &complete_counts,
            key_count,
            kept_block_count,
            compress_ratio,
        )
    }

    pub(super) fn query_ends_and_complete_counts(
        &self,
        queries: &IndexerQueries,
        compress_ratio: i32,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let runtime = &self.runtime;
        if (1..=super::sparse_attention_kernels::SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS)
            .contains(&queries.token_count)
            && compress_ratio > 0
        {
            // Small decode/verify batches (`1..=16` rows) fit inline on the
            // host, avoiding 4 GPU launches (`Arange + Add + AsType + FloorDivide`)
            // per full-attention layer (40 launches per forward).
            let count = queries.token_count as usize;
            let mut query_ends_host = Vec::with_capacity(count);
            let mut complete_counts_host = Vec::with_capacity(count);
            for offset in 0..queries.token_count {
                let query_end = queries.past_token_count + 1 + offset;
                query_ends_host.push(query_end);
                complete_counts_host.push(query_end.div_euclid(compress_ratio));
            }
            return Ok((
                runtime.array_from_i32(&query_ends_host, &[queries.token_count])?,
                runtime.array_from_i32(&complete_counts_host, &[queries.token_count])?,
            ));
        }
        let query_ends = runtime.astype(
            &runtime.add(
                &runtime.arange_i32(0, queries.token_count)?,
                &runtime.array_from_i32(&[queries.past_token_count + 1], &[1])?,
            )?,
            MlxDtype::Int32,
        )?;
        let complete_counts = runtime.floor_divide(
            &query_ends,
            &runtime.array_from_i32(&[compress_ratio], &[1])?,
        )?;
        Ok((query_ends, complete_counts))
    }

    fn fused_sparse_attention_mask(
        &self,
        kept_blocks: &MlxArray,
        queries: &IndexerQueries,
        key_count: i32,
        compress_ratio: i32,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let Some(kernels) = self.lane_mixing_kernels() else {
            return Ok(None);
        };
        Ok(kernels.sparse_attention_mask(
            &self.runtime,
            kept_blocks,
            queries.past_token_count,
            key_count,
            compress_ratio,
        )?)
    }

    /// `[1, tokens, kept]`: each query's best-scoring complete blocks.
    pub(super) fn highest_scoring_blocks(
        &self,
        queries: &IndexerQueries,
        indexer_keys: &SubBlockIndexerKeys<'_>,
        complete_counts: &MlxArray,
        kept_block_count: i32,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let block_count = indexer_keys.block_keys.shape()[2];
        let inv_sqrt_d = (architecture.indexer_head_dimension as f32).sqrt().recip();
        if let (Some(centroids), Some(radii), Some(sparse_kernels)) = (
            indexer_keys.superblock_centroids,
            indexer_keys.superblock_radii,
            self.sparse_attention_kernels(),
        ) && let Some(selected) = sparse_kernels.select_branch_and_bound_topk_blocks(
            &self.runtime,
            &super::sparse_attention_branch_and_bound::QsaBranchAndBoundInputs::from_pyramid(
                (&queries.rotated, indexer_keys.block_keys, complete_counts),
                (centroids, radii),
                (block_count, kept_block_count, inv_sqrt_d),
            ),
        )? {
            return Ok(selected);
        }
        let scores =
            self.masked_block_scores(queries, indexer_keys, complete_counts, architecture)?;
        self.select_topk_blocks_from_scores(&scores, kept_block_count)
    }

    pub(super) fn select_topk_blocks_from_scores(
        &self,
        scores: &MlxArray,
        kept_block_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        if let Some(sparse_kernels) = self.sparse_attention_kernels()
            && let Some(selected) =
                sparse_kernels
                    .prefill
                    .topk_block_indices(runtime, scores, kept_block_count)?
        {
            return Ok(selected);
        }
        let block_count = scores.shape()[2];
        let token_count = scores.shape()[1];
        let partitioned = runtime.argpartition_axis(scores, block_count - kept_block_count, -1)?;
        Ok(runtime.slice(
            &partitioned,
            &[0, 0, block_count - kept_block_count],
            &[1, token_count, block_count],
            &[1, 1, 1],
        )?)
    }

    /// `[1, tokens, blocks]` float32 scores with `-inf` on incomplete blocks.
    pub(super) fn masked_block_scores(
        &self,
        queries: &IndexerQueries,
        indexer_keys: &SubBlockIndexerKeys<'_>,
        complete_counts: &MlxArray,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let inverse_sqrt_head_dimension =
            (architecture.indexer_head_dimension as f32).sqrt().recip();
        let block_count = indexer_keys.block_keys.shape()[2];
        if let Some(sparse_kernels) = self.sparse_attention_kernels() {
            if let Some(direct_scores) = sparse_kernels.indexer_block_scores_direct(
                runtime,
                &queries.rotated,
                indexer_keys.block_keys,
                complete_counts,
                block_count,
                inverse_sqrt_head_dimension,
            )? {
                return Ok(direct_scores);
            }
            if let Some(nax_scores) = sparse_kernels.prefill.indexer_block_scores_prefill_nax(
                runtime,
                &super::sparse_attention_prefill_kernels::PrefillIndexerBlockScoreInputs {
                    queries: &queries.rotated,
                    block_keys: indexer_keys.block_keys,
                    complete_counts,
                    block_count,
                    inverse_sqrt_head_dimension,
                },
            )? {
                return Ok(nax_scores);
            }
        }
        // Which blocks win is a discrete choice, so score in float32 as the
        // reference does: rounded products flip the blocks near the cut.
        let queries_f32 = runtime.astype(&queries.rotated, MlxDtype::Float32)?;
        let products = if let Some(keys_f32_transposed) = indexer_keys.block_keys_f32_transposed {
            runtime.matmul(&queries_f32, keys_f32_transposed)?
        } else {
            runtime.matmul(
                &queries_f32,
                &runtime.transpose_axes(
                    &runtime.astype(indexer_keys.block_keys, MlxDtype::Float32)?,
                    &[0, 1, 3, 2],
                )?,
            )?
        };
        if let Some(kernels) = self.lane_mixing_kernels()
            && let Some(fused_scores) = kernels.indexer_block_scores(
                runtime,
                &products,
                complete_counts,
                inverse_sqrt_head_dimension,
            )?
        {
            return Ok(fused_scores);
        }
        super::sparse_attention_indexer_folding::composed_masked_block_scores(
            runtime,
            &products,
            complete_counts,
            queries.token_count,
            block_count,
            inverse_sqrt_head_dimension,
        )
    }
}

impl crate::state::model_base_ext::Qwen4ModelRef<'_> {
    /// `[1, tokens, keys]`: true on every token of a kept block.
    fn tokens_of_kept_blocks(
        &self,
        kept_blocks: &MlxArray,
        complete_counts: &MlxArray,
        token_count: i32,
        key_count: i32,
        compress_ratio: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let (token_indices, is_valid) = self.kept_block_token_indices(
            kept_blocks,
            complete_counts,
            token_count,
            compress_ratio,
        )?;
        // An incomplete block points at one spare column, dropped below.
        let spare_column = runtime.array_from_i32(&[key_count], &[1])?;
        let token_indices = runtime.where_select(&is_valid, &token_indices, &spare_column)?;
        let empty = runtime.zeros(&[1, token_count, key_count + 1], MlxDtype::Bool)?;
        let marked = runtime.put_along_axis(&empty, &token_indices, &is_valid, -1)?;
        Ok(runtime.slice(
            &marked,
            &[0, 0, 0],
            &[1, token_count, key_count],
            &[1, 1, 1],
        )?)
    }

    /// Every token position of every kept block, with whether its block is
    /// complete; both `[1, tokens, kept * compress_ratio]`.
    fn kept_block_token_indices(
        &self,
        kept_blocks: &MlxArray,
        complete_counts: &MlxArray,
        token_count: i32,
        compress_ratio: i32,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let runtime = &self.runtime;
        let kept_block_count = kept_blocks.shape()[2];
        let kept_blocks = runtime.astype(kept_blocks, MlxDtype::Int32)?;
        let block_is_complete = runtime.less(
            &kept_blocks,
            &runtime.reshape(complete_counts, &[1, token_count, 1])?,
        )?;
        let first_tokens = runtime.multiply_scalar(&kept_blocks, compress_ratio as f32)?;
        let token_indices = runtime.add(
            &runtime.astype(&runtime.expand_dims(&first_tokens, -1)?, MlxDtype::Int32)?,
            &runtime.reshape(
                &runtime.arange_i32(0, compress_ratio)?,
                &[1, 1, 1, compress_ratio],
            )?,
        )?;
        let token_indices = runtime.reshape(
            &token_indices,
            &[1, token_count, kept_block_count * compress_ratio],
        )?;
        let is_valid = runtime.reshape(
            &runtime.broadcast_to(
                &runtime.expand_dims(&block_is_complete, -1)?,
                &[1, token_count, kept_block_count, compress_ratio],
            )?,
            &[1, token_count, kept_block_count * compress_ratio],
        )?;
        Ok((token_indices, is_valid))
    }

    /// Kept blocks plus the unfinished block for a query past the budget,
    /// every earlier token otherwise; `[1, 1, tokens, keys]`.
    #[allow(clippy::too_many_arguments)]
    fn sparse_or_causal_mask(
        &self,
        selected_tokens: &MlxArray,
        query_ends: &MlxArray,
        complete_counts: &MlxArray,
        key_count: i32,
        kept_block_count: i32,
        compress_ratio: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let token_count = query_ends.shape()[0];
        let key_positions =
            runtime.reshape(&runtime.arange_i32(0, key_count)?, &[1, 1, key_count])?;
        let query_ends = runtime.reshape(query_ends, &[1, token_count, 1])?;
        let before_query_end = runtime.less(&key_positions, &query_ends)?;
        let tail = self.unfinished_block_tokens(
            &key_positions,
            &before_query_end,
            complete_counts,
            compress_ratio,
        )?;
        let past_budget = runtime.greater(
            &runtime.reshape(complete_counts, &[1, token_count, 1])?,
            &runtime.array_from_i32(&[kept_block_count], &[1])?,
        )?;
        let sparse = runtime.logical_or(selected_tokens, &tail)?;
        let mask = runtime.where_select(&past_budget, &sparse, &before_query_end)?;
        Ok(runtime.expand_dims(&mask, 1)?)
    }

    /// `[1, tokens, keys]`: the tokens after each query's last complete
    /// block, up to the query itself.
    fn unfinished_block_tokens(
        &self,
        key_positions: &MlxArray,
        before_query_end: &MlxArray,
        complete_counts: &MlxArray,
        compress_ratio: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let token_count = complete_counts.shape()[0];
        let tail_starts = runtime.astype(
            &runtime.multiply_scalar(
                &runtime.reshape(complete_counts, &[1, token_count, 1])?,
                compress_ratio as f32,
            )?,
            MlxDtype::Int32,
        )?;
        Ok(runtime.logical_and(
            &runtime.greater_equal(key_positions, &tail_starts)?,
            before_query_end,
        )?)
    }
}
