//! Split causal-prefix and sub-blocked masked SDPA execution for Qwen4 /
//! Flash-Next sparse full attention.

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::astro_decoder_state_cache::FullAttentionKeyValueState;
use crate::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use crate::qwen3_5_core::model::Qwen3_5ModelBase;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights;

use super::sparse_attention::{IndexerQueries, SubBlockIndexerKeys};
use super::sparse_attention_gathered::should_use_gathered_sparse_attention;
use super::sparse_attention_kernels::should_use_in_place_sparse_attention;

/// Maximum sparse-attention queries per masked SDPA sub-block so earlier
/// queries past the indexer budget do not pay masked SDPA over later keys
/// that are causally masked out anyway.
const SPARSE_ATTENTION_QUERY_BLOCK_TOKENS: i32 = 512;

pub(super) struct SparseAttentionPlan {
    pub(super) causal_query_count: i32,
    pub(super) sparse_indexer_queries: IndexerQueries,
    pub(super) block_keys: MlxArray,
    pub(super) block_keys_f32_transposed: Option<MlxArray>,
}

impl Qwen3_5ModelBase {
    /// Runs native causal SDPA on any prefix queries inside the indexer budget
    /// and sub-blocked masked SDPA on queries past the budget, then applies
    /// the compiled output gate and output projection.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_split_sparse_full_attention(
        &self,
        block_input: &MlxArray,
        token_count: i32,
        rope_offset_tokens: i32,
        attention_weights: &Qwen3_5FullAttentionWeights,
        key_value_state: &mut FullAttentionKeyValueState,
        sparse_plan: &SparseAttentionPlan,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let inputs = self.rotated_attention_inputs(
            block_input,
            token_count,
            rope_offset_tokens,
            attention_weights,
            None,
        )?;
        let (active_keys, active_values) = self.append_rotated_tensors_to_kv_state(
            key_value_state,
            &inputs.rotated_keys,
            &inputs.transposed_values,
        )?;
        let head_dimension = self.config.head_dimension() as i32;
        let attention_scale = (head_dimension as f32).sqrt().recip();
        let mut attended_segments = Vec::new();
        if sparse_plan.causal_query_count > 0 {
            attended_segments.push(self.causal_prefix_attention_segment(
                &inputs.rotated_queries,
                &active_keys,
                &active_values,
                rope_offset_tokens,
                sparse_plan.causal_query_count,
                attention_scale,
            )?);
        }
        let kv_slabs = key_value_state
            .keys_state()
            .zip(key_value_state.values_state());
        self.append_sparse_sub_block_segments(
            &mut attended_segments,
            &inputs.rotated_queries,
            (&active_keys, &active_values),
            kv_slabs,
            rope_offset_tokens,
            sparse_plan,
            attention_scale,
            architecture,
        )?;
        let attended = if attended_segments.len() == 1 {
            attended_segments
                .pop()
                .expect("single sparse attention segment present")
        } else {
            let segment_refs: Vec<&MlxArray> = attended_segments.iter().collect();
            runtime.concatenate_axis(&segment_refs, 2)?
        };
        let attended = runtime.reshape(
            &runtime.transpose_axes(&attended, &[0, 2, 1, 3])?,
            &[1, token_count, -1],
        )?;
        let gated = if token_count > 1 {
            runtime.apply_compiled_attention_output_gate(
                &self.compiled_elementwise_graphs,
                &attended,
                &inputs.output_gate,
            )?
        } else {
            runtime.multiply(&attended, &runtime.sigmoid(&inputs.output_gate)?)?
        };
        self.quantized_linear(&gated, &attention_weights.output_projection)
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

    #[allow(clippy::too_many_arguments)]
    fn append_sparse_sub_block_segments(
        &self,
        attended_segments: &mut Vec<MlxArray>,
        rotated_queries: &MlxArray,
        active_kv: (&MlxArray, &MlxArray),
        kv_slabs: Option<(&MlxArray, &MlxArray)>,
        rope_offset_tokens: i32,
        sparse_plan: &SparseAttentionPlan,
        attention_scale: f32,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<(), TextExecutionError> {
        let total_sparse_query_count = sparse_plan.sparse_indexer_queries.token_count;
        let mut sub_block_offset = 0_i32;
        while sub_block_offset < total_sparse_query_count {
            let sub_block_token_count = (total_sparse_query_count - sub_block_offset)
                .min(SPARSE_ATTENTION_QUERY_BLOCK_TOKENS);
            attended_segments.push(self.run_one_sparse_sub_block(
                rotated_queries,
                active_kv,
                kv_slabs,
                rope_offset_tokens,
                sparse_plan,
                sub_block_offset,
                sub_block_token_count,
                attention_scale,
                architecture,
            )?);
            sub_block_offset += sub_block_token_count;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_one_sparse_sub_block(
        &self,
        rotated_queries: &MlxArray,
        active_kv: (&MlxArray, &MlxArray),
        kv_slabs: Option<(&MlxArray, &MlxArray)>,
        rope_offset_tokens: i32,
        sparse_plan: &SparseAttentionPlan,
        sub_block_offset: i32,
        sub_block_token_count: i32,
        attention_scale: f32,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let (active_keys, active_values) = active_kv;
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
        };
        let sub_block_queries = slice_axis(runtime, rotated_queries, 2, query_start, query_end)?;
        let kept_block_count = architecture.indexer_selected_block_count() as i32;
        if let Some(slabs) = kv_slabs
            && should_use_in_place_sparse_attention(
                sub_block_token_count,
                sub_block_key_count,
                kept_block_count,
                compress_ratio,
            )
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
        let active_sub_block_keys = slice_axis(runtime, active_keys, 2, 0, sub_block_key_count)?;
        let active_sub_block_values =
            slice_axis(runtime, active_values, 2, 0, sub_block_key_count)?;
        if should_use_gathered_sparse_attention(
            sub_block_token_count,
            sub_block_key_count,
            kept_block_count,
            compress_ratio,
        ) {
            return self.run_gathered_sparse_attention(
                &sub_block_queries,
                &active_sub_block_keys,
                &active_sub_block_values,
                &sub_block_indexer_queries,
                &sub_block_indexer_keys,
                sub_block_key_count,
                attention_scale,
                architecture,
            );
        }
        let sub_block_mask = self.selected_token_mask(
            &sub_block_indexer_queries,
            &sub_block_indexer_keys,
            sub_block_key_count,
            architecture,
        )?;
        Ok(runtime.masked_scaled_dot_product_attention(
            &sub_block_queries,
            &active_sub_block_keys,
            &active_sub_block_values,
            attention_scale,
            &sub_block_mask,
        )?)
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

#[cfg(test)]
mod tests {
    use super::causal_prefix_query_count;

    #[test]
    fn should_split_queries_at_exact_first_sparse_block_boundary() {
        // 512 kept blocks * compress ratio 4 -> positions 0..=2050 have at most
        // 512 complete blocks; position 2051 completes block 513.
        assert_eq!(causal_prefix_query_count(0, 4096, 512, 4), 2051);
        assert_eq!(causal_prefix_query_count(2050, 10, 512, 4), 1);
        assert_eq!(causal_prefix_query_count(2051, 10, 512, 4), 0);
    }

    #[test]
    fn should_keep_all_queries_causal_when_chunk_ends_inside_budget() {
        assert_eq!(causal_prefix_query_count(0, 2051, 512, 4), 2051);
        assert_eq!(causal_prefix_query_count(100, 500, 512, 4), 500);
    }

    #[test]
    fn should_return_zero_causal_prefix_for_invalid_or_empty_ranges() {
        assert_eq!(causal_prefix_query_count(0, 0, 512, 4), 0);
        assert_eq!(causal_prefix_query_count(0, -5, 512, 4), 0);
        assert_eq!(causal_prefix_query_count(0, 128, 512, 0), 0);
        assert_eq!(causal_prefix_query_count(4096, 512, 512, 4), 0);
    }
}
