//! Split causal-prefix and sub-blocked masked SDPA execution for Qwen4 /
//! Flash-Next sparse full attention.

use mlx_bridge::{MlxArray, MlxDtype};
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use crate::qwen4_exp::astro_decoder_state_cache::FullAttentionKeyValueState;

use super::sparse_attention::{IndexerQueries, SubBlockIndexerKeys};
use super::sparse_attention_gathered::should_use_gathered_sparse_attention;
use super::sparse_attention_kernels::{
    SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS, should_use_in_place_sparse_attention,
};

/// Maximum sparse-attention queries per masked SDPA sub-block so earlier
/// queries past the indexer budget do not pay masked SDPA over later keys
/// that are causally masked out anyway.
const SPARSE_ATTENTION_QUERY_BLOCK_TOKENS: i32 = 512;
/// Maximum queries per sub-block when the single-launch in-place sparse prefill
/// SDPA kernel executes (no dense `[1, 1, Q, K]` mask is materialized).
/// 12-round `mlx-performance-profiler` verdicts (`qwen4-kernel-verdicts`)
/// proved `2048` beats `512` by `-4.9%` GPU span (12/12 rounds) at `K = 16K`,
/// while keeping the `[1, H_IDX, Q, B]` float32 indexer `products` working
/// buffer bounded under `MAX_IN_PLACE_INDEXER_PRODUCTS_ELEMENTS`.
const IN_PLACE_SPARSE_MAX_QUERY_BLOCK_TOKENS: i32 = 2_048;
/// Cap on `Q * B` for the `[1, H_IDX, Q, B]` float32 indexer `products` tensor
/// (~160 MB for `H_IDX = 4`), selecting `Q = 2048` through ~20K context,
/// `Q = 1024` through ~40K context, and `Q = 512` at 64K+ context.
const MAX_IN_PLACE_INDEXER_QUERY_BLOCK_PRODUCT: i64 = 10_485_760;

pub(crate) struct SparseAttentionPlan {
    pub(crate) causal_query_count: i32,
    pub(crate) sparse_indexer_queries: IndexerQueries,
    pub(crate) block_keys: MlxArray,
    pub(crate) block_keys_f32_transposed: Option<MlxArray>,
    pub(crate) superblock_centroids: Option<MlxArray>,
    pub(crate) superblock_radii: Option<MlxArray>,
}

/// Shared per-layer arguments passed from `forward_sparse_full_attention` into
/// both full-retention and offloaded paged sparse attention execution paths.
pub(crate) struct SparseAttentionForwardContext<'a> {
    pub(crate) layer_index: usize,
    pub(crate) token_count: i32,
    pub(crate) rope_offset_tokens: i32,
    pub(crate) architecture: &'a Qwen4ExpArchitecture,
}

pub(crate) type OffloadedSparseKvSessionHandle =
    std::rc::Rc<std::cell::RefCell<super::super::sparse_kv_offload::OffloadedSparseKvSession>>;
pub(crate) type PrefillTailWarmupState = (
    super::super::sparse_kv_offload::PrefillTailWarmupTracker,
    u32,
);

pub(crate) struct SparseAttentionOffloadControls<'a> {
    pub(crate) offloaded_session: Option<&'a OffloadedSparseKvSessionHandle>,
    pub(crate) prefill_tail_warmup: Option<&'a mut PrefillTailWarmupState>,
    pub(crate) retain_tail_for_rewind: bool,
}

impl crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef<'_> {
    /// Runs the fused `[q; k; v; index_qk]` projection once when present on
    /// `attention_weights`, returning `(Some(combined), Some(indexer_qk))` so
    /// Qwen 4 full-attention layers eliminate the separate `index_qk_proj`
    /// matmul launch on both causal and sparse paths (issue #3092).
    ///
    /// When Apple Neural Engine `Attention-IN` Thermal Offload (#3662) is active
    /// for `(layer_index, token_count)`, offloads `[q; k; v]` (`9,216` rows) to
    /// ANE and executes only the compact `index_qk_proj` (`640` rows) on GPU so
    /// QSA top-K block selection keeps 100% exact GPU precision.
    pub(super) fn project_fused_qkv_and_indexer(
        &self,
        layer_index: Option<usize>,
        block_input: &MlxArray,
        attention_weights: &crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights,
        indexer: Option<&crate::qwen4_exp::state::layer_weights::SparseAttentionIndexerWeights>,
        pre_prepared_ane_tiles: Option<
            &crate::qwen3_5_core::model::attention::mixer_out_engine::PrePreparedAneInputTiles,
        >,
    ) -> Result<super::sparse_attention_ane_in::SparseProjectedQkv, TextExecutionError> {
        if let Some(ane_projected) = self.try_project_full_attention_in_on_ane(
            layer_index,
            block_input,
            attention_weights,
            indexer,
        )? {
            return Ok(ane_projected);
        }
        if let Some(async_gate_projected) = self.try_prepare_async_full_attention_gate_and_prefix(
            layer_index,
            block_input,
            attention_weights,
            pre_prepared_ane_tiles,
        )? {
            return Ok(async_gate_projected);
        }
        self.project_standard_fused_qkv_and_indexer(block_input, attention_weights)
    }

    pub(super) fn execute_sparse_full_attention_plan(
        &self,
        forward_context: &SparseAttentionForwardContext<'_>,
        qkv: (&MlxArray, &MlxArray, &MlxArray),
        key_value_state: &mut FullAttentionKeyValueState,
        sparse_plan: &SparseAttentionPlan,
        offload_controls: SparseAttentionOffloadControls<'_>,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(session_handle) = offload_controls.offloaded_session
            && session_handle.try_borrow().ok().is_some_and(|session| {
                session.has_offloaded_layer(forward_context.layer_index as u16)
            })
        {
            self.execute_offloaded_sparse_full_attention(
                forward_context,
                qkv,
                key_value_state,
                sparse_plan,
                session_handle,
                offload_controls.retain_tail_for_rewind,
            )
        } else {
            self.execute_split_sparse_full_attention(
                forward_context,
                qkv,
                key_value_state,
                sparse_plan,
                offload_controls.prefill_tail_warmup,
            )
        }
    }

    /// Runs native causal SDPA on any prefix queries inside the indexer budget
    /// and sub-blocked masked SDPA on queries past the budget.
    pub(super) fn execute_split_sparse_full_attention(
        &self,
        context: &SparseAttentionForwardContext<'_>,
        qkv: (&MlxArray, &MlxArray, &MlxArray),
        key_value_state: &mut FullAttentionKeyValueState,
        sparse_plan: &SparseAttentionPlan,
        prefill_tail_warmup: Option<&mut (
            super::super::sparse_kv_offload::PrefillTailWarmupTracker,
            u32,
        )>,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let (rotated_queries, rotated_keys, transposed_values) = qkv;
        let (active_keys, active_values) = self.append_rotated_tensors_to_kv_state(
            key_value_state,
            rotated_keys,
            transposed_values,
        )?;
        let attention_scale = self.attention_logit_scale();
        let mut attended_segments = Vec::new();
        if sparse_plan.causal_query_count > 0 {
            attended_segments.push(self.causal_prefix_attention_segment(
                rotated_queries,
                &active_keys,
                &active_values,
                context.rope_offset_tokens,
                sparse_plan.causal_query_count,
                attention_scale,
            )?);
        }
        let kv_slabs = key_value_state
            .keys_state()
            .zip(key_value_state.values_state());
        self.append_sparse_sub_block_segments(
            context.layer_index,
            &mut attended_segments,
            rotated_queries,
            (&active_keys, &active_values),
            kv_slabs,
            context.rope_offset_tokens,
            sparse_plan,
            attention_scale,
            context.architecture,
            prefill_tail_warmup,
        )?;
        if attended_segments.len() == 1 {
            Ok(attended_segments
                .pop()
                .expect("single sparse attention segment present"))
        } else {
            let segment_refs: Vec<&MlxArray> = attended_segments.iter().collect();
            Ok(runtime.concatenate_axis(&segment_refs, 2)?)
        }
    }

    fn causal_prefix_attention_segment(
        &self,
        rotated_queries: &MlxArray,
        active_keys: &MlxArray,
        active_values: &MlxArray,
        rope_offset_tokens: i32,
        causal_query_count: i32,
        attention_scale: f32,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let query_heads = rotated_queries.shape()[1];
        let kv_heads = active_keys.shape()[1];
        let head_dimension = rotated_queries.shape()[3];
        let prefix_key_count = rope_offset_tokens + causal_query_count;
        let prefix_queries = runtime.slice(
            rotated_queries,
            &[0, 0, 0, 0],
            &[1, query_heads, causal_query_count, head_dimension],
            &[1, 1, 1, 1],
        )?;
        let kv_format = self.active_kv_cache_format();
        if kv_format.is_quantized() {
            let quant_kernels = self.quantized_kv_kernels().ok_or(
                TextExecutionError::InvalidInput {
                    description:
                        "quantized causal prefix attention requires proven quantized KV kernels",
                },
            )?;
            return Ok(quant_kernels.attend_causal_prefill(
                runtime,
                &crate::qwen3_5_core::model_math::quantized_kv_attention::QuantizedKvAttentionInputs {
                    queries: &prefix_queries,
                    key_slab: active_keys,
                    value_slab: active_values,
                    context_length: rope_offset_tokens,
                    scale: attention_scale,
                    kv_format,
                },
            )?);
        }
        let prefix_keys = runtime.slice(
            active_keys,
            &[0, 0, 0, 0],
            &[1, kv_heads, prefix_key_count, head_dimension],
            &[1, 1, 1, 1],
        )?;
        let prefix_values = runtime.slice(
            active_values,
            &[0, 0, 0, 0],
            &[1, kv_heads, prefix_key_count, head_dimension],
            &[1, 1, 1, 1],
        )?;
        if causal_query_count > 1 {
            Ok(runtime.causal_scaled_dot_product_attention(
                &prefix_queries,
                &prefix_keys,
                &prefix_values,
                attention_scale,
            )?)
        } else {
            Ok(runtime.scaled_dot_product_attention(
                &prefix_queries,
                &prefix_keys,
                &prefix_values,
                attention_scale,
            )?)
        }
    }

    fn supports_nax_prefill_sdpa(
        &self,
        rotated_queries: &MlxArray,
        active_keys: &MlxArray,
        architecture: &Qwen4ExpArchitecture,
    ) -> bool {
        if self.active_kv_cache_format().is_quantized() {
            return false;
        }
        let query_heads = rotated_queries.shape()[1];
        let kv_heads = active_keys.shape()[1];
        let head_dimension = rotated_queries.shape()[3];
        if kv_heads <= 0 || query_heads % kv_heads != 0 {
            return false;
        }
        use crate::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt as _;
        self.sparse_attention_kernels().is_some_and(|kernels| {
            kernels.prefill.supports_nax_prefill_geometry(
                query_heads / kv_heads,
                head_dimension,
                architecture.indexer_compress_ratio as i32,
                architecture.indexer_selected_block_count() as i32,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn append_sparse_sub_block_segments(
        &self,
        layer_index: usize,
        attended_segments: &mut Vec<MlxArray>,
        rotated_queries: &MlxArray,
        active_kv: (&MlxArray, &MlxArray),
        kv_slabs: Option<(&MlxArray, &MlxArray)>,
        rope_offset_tokens: i32,
        sparse_plan: &SparseAttentionPlan,
        attention_scale: f32,
        architecture: &Qwen4ExpArchitecture,
        mut prefill_tail_warmup: Option<&mut (
            super::super::sparse_kv_offload::PrefillTailWarmupTracker,
            u32,
        )>,
    ) -> Result<(), TextExecutionError> {
        let total_sparse_query_count = sparse_plan.sparse_indexer_queries.token_count;
        let nax_prefill_enabled =
            self.supports_nax_prefill_sdpa(rotated_queries, active_kv.0, architecture);
        let query_block_tokens = if self.active_kv_cache_format().is_quantized() {
            SPARSE_ATTENTION_QUERY_BLOCK_TOKENS
        } else if sparse_plan.superblock_centroids.is_some() && kv_slabs.is_some() {
            IN_PLACE_SPARSE_MAX_QUERY_BLOCK_TOKENS
        } else {
            sparse_query_block_tokens(
                kv_slabs.is_some(),
                rope_offset_tokens + sparse_plan.causal_query_count + total_sparse_query_count,
                total_sparse_query_count,
                architecture.indexer_selected_block_count() as i32,
                architecture.indexer_compress_ratio as i32,
                nax_prefill_enabled,
            )
        };
        let is_dense_fallback_chunking = query_block_tokens == SPARSE_ATTENTION_QUERY_BLOCK_TOKENS;
        let mut sub_block_offset = 0_i32;
        while sub_block_offset < total_sparse_query_count {
            let sub_block_token_count = next_sparse_sub_block_token_count(
                total_sparse_query_count - sub_block_offset,
                query_block_tokens,
                is_dense_fallback_chunking,
            );
            attended_segments.push(self.run_one_sparse_sub_block(
                layer_index,
                rotated_queries,
                active_kv,
                kv_slabs,
                rope_offset_tokens,
                sparse_plan,
                sub_block_offset,
                sub_block_token_count,
                attention_scale,
                architecture,
                nax_prefill_enabled,
                prefill_tail_warmup.as_deref_mut(),
            )?);
            sub_block_offset += sub_block_token_count;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_one_sparse_sub_block(
        &self,
        layer_index: usize,
        rotated_queries: &MlxArray,
        active_kv: (&MlxArray, &MlxArray),
        kv_slabs: Option<(&MlxArray, &MlxArray)>,
        rope_offset_tokens: i32,
        sparse_plan: &SparseAttentionPlan,
        sub_block_offset: i32,
        sub_block_token_count: i32,
        attention_scale: f32,
        architecture: &Qwen4ExpArchitecture,
        nax_prefill_enabled: bool,
        prefill_tail_warmup: Option<&mut (
            super::super::sparse_kv_offload::PrefillTailWarmupTracker,
            u32,
        )>,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let total_sparse_query_count = sparse_plan.sparse_indexer_queries.token_count;
        let query_start = sparse_plan.causal_query_count + sub_block_offset;
        let query_end = query_start + sub_block_token_count;
        let sub_block_key_count = rope_offset_tokens + query_end;
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        let sub_block_count = sub_block_key_count / compress_ratio;
        let sub_block_indexer_queries = slice_indexer_queries(
            runtime,
            &sparse_plan.sparse_indexer_queries,
            rope_offset_tokens + query_start,
            sub_block_offset,
            sub_block_token_count,
            total_sparse_query_count,
        )?;
        let (sub_block_keys, sub_block_keys_f32_transposed) =
            slice_sub_block_indexer_keys(runtime, sparse_plan, sub_block_count)?;
        let sub_block_indexer_keys = SubBlockIndexerKeys {
            block_keys: &sub_block_keys,
            block_keys_f32_transposed: sub_block_keys_f32_transposed.as_ref(),
            superblock_centroids: sparse_plan.superblock_centroids.as_ref(),
            superblock_radii: sparse_plan.superblock_radii.as_ref(),
        };
        let sub_block_queries = slice_axis(runtime, rotated_queries, 2, query_start, query_end)?;
        if let Some((tracker, total_prompt_tokens)) = prefill_tail_warmup {
            self.record_sub_block_prefill_warmup(
                layer_index,
                (rope_offset_tokens + query_start) as u32,
                sub_block_token_count as u32,
                *total_prompt_tokens,
                &sub_block_indexer_queries,
                &sub_block_indexer_keys,
                architecture,
                tracker,
            )?;
        }
        let kept_block_count = architecture.indexer_selected_block_count() as i32;
        let use_in_place = should_use_in_place_sparse_attention(
            sub_block_token_count,
            sub_block_key_count,
            kept_block_count,
            compress_ratio,
            nax_prefill_enabled,
        ) || (self.active_kv_cache_format().is_quantized()
            && sub_block_token_count <= SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS);
        if let Some(slabs) = kv_slabs
            && use_in_place
            && let Some(in_place_attended) = self.try_in_place_sparse_attention(
                &sub_block_queries,
                slabs,
                &sub_block_indexer_queries,
                &sub_block_indexer_keys,
                attention_scale,
                architecture,
            )?
        {
            return Ok(in_place_attended);
        }
        self.run_fallback_sparse_sub_block(
            &sub_block_queries,
            active_kv,
            &sub_block_indexer_queries,
            &sub_block_indexer_keys,
            sub_block_token_count,
            sub_block_key_count,
            kept_block_count,
            compress_ratio,
            attention_scale,
            architecture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_fallback_sparse_sub_block(
        &self,
        sub_block_queries: &MlxArray,
        active_kv: (&MlxArray, &MlxArray),
        sub_block_indexer_queries: &IndexerQueries,
        sub_block_indexer_keys: &SubBlockIndexerKeys<'_>,
        sub_block_token_count: i32,
        sub_block_key_count: i32,
        kept_block_count: i32,
        compress_ratio: i32,
        attention_scale: f32,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let (active_keys, active_values) = active_kv;
        let sliced_keys = slice_axis(runtime, active_keys, 2, 0, sub_block_key_count)?;
        let sliced_values = slice_axis(runtime, active_values, 2, 0, sub_block_key_count)?;
        let (active_sub_block_keys, active_sub_block_values) = self
            .decode_kv_tensors_if_quantized(
                &sliced_keys,
                &sliced_values,
                sub_block_queries.dtype(),
                sub_block_queries.shape()[3],
            )?;
        if should_use_gathered_sparse_attention(
            sub_block_token_count,
            sub_block_key_count,
            kept_block_count,
            compress_ratio,
        ) {
            return self.run_gathered_sparse_attention(
                sub_block_queries,
                &active_sub_block_keys,
                &active_sub_block_values,
                sub_block_indexer_queries,
                sub_block_indexer_keys,
                sub_block_key_count,
                attention_scale,
                architecture,
            );
        }
        let sub_block_mask = self.selected_token_mask(
            sub_block_indexer_queries,
            sub_block_indexer_keys,
            sub_block_key_count,
            architecture,
        )?;
        Ok(runtime.masked_scaled_dot_product_attention(
            sub_block_queries,
            &active_sub_block_keys,
            &active_sub_block_values,
            attention_scale,
            &sub_block_mask,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_sub_block_prefill_warmup(
        &self,
        layer_index: usize,
        first_query_pos: u32,
        sub_block_token_count: u32,
        total_prompt_tokens: u32,
        sub_block_indexer_queries: &IndexerQueries,
        sub_block_indexer_keys: &SubBlockIndexerKeys<'_>,
        architecture: &Qwen4ExpArchitecture,
        tracker: &mut super::super::sparse_kv_offload::PrefillTailWarmupTracker,
    ) -> Result<(), TextExecutionError> {
        let window_start = total_prompt_tokens.saturating_sub(tracker.window_tokens());
        if first_query_pos + sub_block_token_count <= window_start {
            return Ok(());
        }
        let (_, complete_counts, kept_blocks, _) = self.select_sparse_blocks_for_sub_block(
            sub_block_indexer_queries,
            sub_block_indexer_keys,
            architecture,
        )?;
        tracker.record_sub_block_from_gpu(
            &self.runtime,
            layer_index as u16,
            first_query_pos,
            total_prompt_tokens,
            &kept_blocks,
            &complete_counts,
        )
    }
}

fn slice_sub_block_indexer_keys(
    runtime: &runtime_integration::MlxRuntime,
    sparse_plan: &SparseAttentionPlan,
    sub_block_count: i32,
) -> Result<(MlxArray, Option<MlxArray>), TextExecutionError> {
    let sub_block_keys = slice_axis(runtime, &sparse_plan.block_keys, 2, 0, sub_block_count)?;
    let sub_block_keys_f32_transposed = match sparse_plan.block_keys_f32_transposed.as_ref() {
        Some(transposed) => Some(slice_axis(runtime, transposed, 3, 0, sub_block_count)?),
        None => None,
    };
    Ok((sub_block_keys, sub_block_keys_f32_transposed))
}

fn slice_indexer_queries(
    runtime: &runtime_integration::MlxRuntime,
    sparse_indexer_queries: &IndexerQueries,
    sub_block_past_token_count: i32,
    sub_block_offset: i32,
    sub_block_token_count: i32,
    total_sparse_query_count: i32,
) -> Result<IndexerQueries, TextExecutionError> {
    if sub_block_token_count == total_sparse_query_count {
        return Ok(IndexerQueries {
            rotated: sparse_indexer_queries.rotated.retain()?,
            past_token_count: sparse_indexer_queries.past_token_count,
            token_count: total_sparse_query_count,
        });
    }
    Ok(IndexerQueries {
        rotated: slice_axis(
            runtime,
            &sparse_indexer_queries.rotated,
            2,
            sub_block_offset,
            sub_block_offset + sub_block_token_count,
        )?,
        past_token_count: sub_block_past_token_count,
        token_count: sub_block_token_count,
    })
}

fn slice_axis(
    runtime: &runtime_integration::MlxRuntime,
    tensor: &MlxArray,
    axis: usize,
    start: i32,
    end: i32,
) -> Result<MlxArray, TextExecutionError> {
    let shape = tensor.shape();
    if start == 0 && end == shape[axis] {
        return Ok(tensor.retain()?);
    }
    let mut starts = [0_i32; 4];
    let mut stops = [shape[0], shape[1], shape[2], shape[3]];
    starts[axis] = start;
    stops[axis] = end;
    Ok(runtime.slice(tensor, &starts, &stops, &[1, 1, 1, 1])?)
}

/// Picks the next sparse sub-block query count. On the dense masked fallback
/// (`is_dense_fallback_chunking`), folds a trailing `< 512` remainder into the
/// penultimate block (e.g., `2045 -> [512, 512, 1021]` instead of `[512, 512, 512, 509]`)
/// so MLX's `D = 256` NAX SDPA never drops below its 512-row fused threshold
/// into unfused `Q @ K^T + Select + Softmax + P @ V` (`-19.5%` GPU on 4K chunks, #3704).
pub(super) fn next_sparse_sub_block_token_count(
    remaining_queries: i32,
    query_block_tokens: i32,
    is_dense_fallback_chunking: bool,
) -> i32 {
    if is_dense_fallback_chunking
        && remaining_queries > query_block_tokens
        && remaining_queries < query_block_tokens.saturating_mul(2)
    {
        return remaining_queries;
    }
    remaining_queries.min(query_block_tokens)
}

/// Selects the sparse sub-block query width: `512` for dense masked fallback,
/// or up to `2048` when the in-place sparse prefill SDPA kernel handles the
/// chunk without materializing a `[1, 1, Q, K]` mask, bounded so the float32
/// indexer `products` buffer stays compact at long contexts (issue #3101).
pub(super) fn sparse_query_block_tokens(
    has_kv_slabs: bool,
    total_key_count: i32,
    sparse_query_count: i32,
    kept_block_count: i32,
    compress_ratio: i32,
    nax_prefill_enabled: bool,
) -> i32 {
    if !has_kv_slabs
        || compress_ratio <= 0
        || !should_use_in_place_sparse_attention(
            sparse_query_count.min(IN_PLACE_SPARSE_MAX_QUERY_BLOCK_TOKENS),
            total_key_count,
            kept_block_count,
            compress_ratio,
            nax_prefill_enabled,
        )
    {
        return SPARSE_ATTENTION_QUERY_BLOCK_TOKENS;
    }
    let total_blocks = (total_key_count / compress_ratio).max(1) as i64;
    for candidate in [IN_PLACE_SPARSE_MAX_QUERY_BLOCK_TOKENS, 1_024] {
        if (candidate as i64) * total_blocks <= MAX_IN_PLACE_INDEXER_QUERY_BLOCK_PRODUCT {
            return candidate;
        }
    }
    SPARSE_ATTENTION_QUERY_BLOCK_TOKENS
}

/// Number of leading queries in `[past_token_count, past_token_count + token_count)`
/// whose completed block count `(position + 1) / compress_ratio` does not exceed
/// `kept_block_count`, so they attend causally to every prior key without
/// indexer selection.
pub(super) fn causal_prefix_query_count(
    past_token_count: i32,
    token_count: i32,
    kept_block_count: i32,
    compress_ratio: i32,
) -> i32 {
    if token_count <= 0 || compress_ratio <= 0 {
        return 0;
    }
    let first_sparse_absolute_position = kept_block_count
        .saturating_add(1)
        .saturating_mul(compress_ratio)
        .saturating_sub(1);
    first_sparse_absolute_position
        .saturating_sub(past_token_count)
        .clamp(0, token_count)
}

impl crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef<'_> {
    /// `[1, tokens, keys]`: the tokens after each query's last complete
    /// block, up to the query itself.
    pub(super) fn unfinished_block_tokens(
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

#[cfg(test)]
#[path = "sparse_attention_sub_blocks_tests.rs"]
mod sparse_attention_sub_blocks_tests;
