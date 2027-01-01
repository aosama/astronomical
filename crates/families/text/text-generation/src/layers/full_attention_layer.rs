//! Pure post-projection GQA full-attention helpers over
//! `FullAttentionKeyValueState`.

use engine_core::astro_decoder_state_cache::FullAttentionKeyValueState;
use engine_core::speculative_decoding::tree_rows::TreeRows;
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxDtype};
use model_primitives::fused_norm_rope_gate::{
    FusedNormRopeAndGateKernels, FusedQkvGateLayout, FusedQkvNormRopeGateOutput,
    FusedQkvNormRopeRequest,
};
use model_primitives::gated_delta::gated_delta_tree::UploadedTreeRowChains;
use model_primitives::row_exact_attention::causal_prefill_sdpa_d256::{
    CausalPrefillSdpaD256Inputs, CausalPrefillSdpaD256Kernel, causal_prefill_sdpa_d256_accepts,
};
use model_primitives::row_exact_attention::row_exact_one_row_attention::{
    RowExactOneRowAttentionInputs, row_exact_one_row_attention, row_exact_one_row_attention_accepts,
};
use model_primitives::row_exact_attention::row_exact_tree_attention::{
    RowExactTreeAttentionInputs, RowExactTreeAttentionKernels, row_exact_tree_attention,
    row_exact_tree_attention_accepts,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::execution_error::TextExecutionError;
use crate::speculative::draft_session::is_contiguous_row_prefix;

/// Geometry parameters for one full-attention Q/K/V normalization and RoPE pass.
#[derive(Clone, Copy)]
pub struct FullAttentionGeometry {
    pub query_head_count: i32,
    pub kv_head_count: i32,
    pub head_dim: i32,
    pub rotary_dim: i32,
    pub rms_norm_epsilon: f32,
    pub rope_base: f32,
}

/// Applies fused QKV split, QK RMSNorm, `[0, 2, 1, 3]` transpose, NeoX RoPE,
/// and optional output-gate extraction over a contiguous fused QKV buffer.
#[allow(clippy::too_many_arguments)]
pub fn try_fused_qkv_norm_rope_gate(
    runtime: &MlxRuntime,
    kernels: Option<&FusedNormRopeAndGateKernels>,
    combined_qkv: &MlxArray,
    gate_layout: FusedQkvGateLayout,
    geometry: FullAttentionGeometry,
    query_norm_weight: &MlxArray,
    key_norm_weight: &MlxArray,
    token_position_offsets: Option<&MlxArray>,
    rope_offset_tokens: i32,
    token_count: i32,
) -> Result<Option<FusedQkvNormRopeGateOutput>, TextExecutionError> {
    let Some(kernels) = kernels else {
        return Ok(None);
    };
    if combined_qkv.shape().get(1) != Some(&token_count) {
        return Ok(None);
    }
    Ok(kernels.try_fused_qkv_norm_rope_gate(
        runtime,
        &FusedQkvNormRopeRequest {
            combined_qkv,
            query_heads: geometry.query_head_count,
            kv_heads: geometry.kv_head_count,
            head_dim: geometry.head_dim,
            query_norm_weight,
            key_norm_weight,
            token_position_offsets,
            rotary_dimension: geometry.rotary_dim,
            rope_offset_tokens,
            cast_back_to_input_dtype: false,
            gate_layout,
        },
    )?)
}

/// Composed QK RMSNorm, head-first transpose, and partial NeoX RoPE fallback
/// used when the fused Metal kernel is unavailable or ineligible.
#[allow(clippy::too_many_arguments)]
pub fn apply_qk_norm_rope_composed(
    runtime: &MlxRuntime,
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    query_norm_weight: &MlxArray,
    key_norm_weight: &MlxArray,
    geometry: FullAttentionGeometry,
    rope_offset_tokens: i32,
) -> Result<(MlxArray, MlxArray, MlxArray), TextExecutionError> {
    apply_qk_norm_rope_with_frequencies(
        runtime,
        queries,
        keys,
        values,
        query_norm_weight,
        key_norm_weight,
        geometry,
        rope_offset_tokens,
        None,
    )
}

/// Composed QK RMSNorm, head-first transpose, and partial NeoX RoPE with
/// optional custom `frequency_denominators` for `linear` / `YaRN` RoPE scaling.
#[allow(clippy::too_many_arguments)]
pub fn apply_qk_norm_rope_with_frequencies(
    runtime: &MlxRuntime,
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    query_norm_weight: &MlxArray,
    key_norm_weight: &MlxArray,
    geometry: FullAttentionGeometry,
    rope_offset_tokens: i32,
    frequency_denominators: Option<&MlxArray>,
) -> Result<(MlxArray, MlxArray, MlxArray), TextExecutionError> {
    let norm_q = runtime.rms_norm(queries, query_norm_weight, geometry.rms_norm_epsilon)?;
    let norm_k = runtime.rms_norm(keys, key_norm_weight, geometry.rms_norm_epsilon)?;
    let head_first_q = runtime.transpose_axes(&norm_q, &[0, 2, 1, 3])?;
    let head_first_k = runtime.transpose_axes(&norm_k, &[0, 2, 1, 3])?;
    let head_first_v = runtime.transpose_axes(values, &[0, 2, 1, 3])?;
    let (rotated_q, rotated_k) = match frequency_denominators {
        Some(freqs) => (
            runtime.rope_with_custom_frequencies(
                &head_first_q,
                geometry.rotary_dim,
                freqs,
                1.0,
                rope_offset_tokens,
            )?,
            runtime.rope_with_custom_frequencies(
                &head_first_k,
                geometry.rotary_dim,
                freqs,
                1.0,
                rope_offset_tokens,
            )?,
        ),
        None => (
            runtime.rope(
                &head_first_q,
                geometry.rotary_dim,
                geometry.rope_base,
                rope_offset_tokens,
            )?,
            runtime.rope(
                &head_first_k,
                geometry.rotary_dim,
                geometry.rope_base,
                rope_offset_tokens,
            )?,
        ),
    };
    Ok((rotated_q, rotated_k, head_first_v))
}

/// Dispatches causal SDPA for multi-token queries (`query_token_count > 1`)
/// and full-prefix SDPA for single-token decode.
pub fn scaled_dot_product_attention_by_query_length(
    runtime: &MlxRuntime,
    rotated_queries: &MlxArray,
    active_keys: &MlxArray,
    active_values: &MlxArray,
    attention_scale: f32,
    query_token_count: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    if query_token_count > 1 {
        Ok(runtime.causal_scaled_dot_product_attention(
            rotated_queries,
            active_keys,
            active_values,
            attention_scale,
        )?)
    } else {
        Ok(runtime.scaled_dot_product_attention(
            rotated_queries,
            active_keys,
            active_values,
            attention_scale,
        )?)
    }
}

/// Transposes head-first attention output `[batch, heads, tokens, dim]` back
/// to `[batch, tokens, heads * dim]` and applies the compiled sigmoid gate.
pub fn merge_and_gate_attention_output(
    runtime: &MlxRuntime,
    compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
    attended: &MlxArray,
    output_gate: &MlxArray,
    batch_size: i32,
    token_count: i32,
    output_width: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let transposed = runtime.transpose_axes(attended, &[0, 2, 1, 3])?;
    let merged = runtime.reshape(&transposed, &[batch_size, token_count, output_width])?;
    Ok(runtime.apply_compiled_attention_output_gate(
        compiled_elementwise_graphs,
        &merged,
        output_gate,
    )?)
}

/// Runs scaled dot-product attention (causal for `query_tokens > 1`, full prefix
/// for `query_tokens == 1`), taking the M5 NAX `head_dim = 256` causal prefill
/// kernel when enabled and eligible, or the row-exact single-row kernel on
/// 1-row decode, then reshapes and applies the compiled sigmoid output gate.
#[allow(clippy::too_many_arguments)]
pub fn apply_sdpa_and_output_gate(
    runtime: &MlxRuntime,
    compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
    row_exact_kernels: Option<&RowExactTreeAttentionKernels>,
    causal_prefill_sdpa_d256_kernel: Option<&CausalPrefillSdpaD256Kernel>,
    rotated_queries: &MlxArray,
    kv_state: &FullAttentionKeyValueState,
    active_keys: &MlxArray,
    active_values: &MlxArray,
    output_gate: &MlxArray,
    attention_scale: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    let query_shape = rotated_queries.shape();
    let batch_size = query_shape[0];
    let query_head_count = query_shape[1];
    let query_token_count = query_shape[2];
    let head_dim = query_shape[3];
    let custom_attended = if let (Some(key_slab), Some(value_slab)) =
        (kv_state.keys_state(), kv_state.values_state())
    {
        if query_token_count > 1
            && let Some(kernel) = causal_prefill_sdpa_d256_kernel
            && kernel.is_enabled()
        {
            let inputs = CausalPrefillSdpaD256Inputs {
                queries: rotated_queries,
                key_slab,
                value_slab,
                active_keys: kv_state.offset_tokens(),
                scale: attention_scale,
            };
            causal_prefill_sdpa_d256_accepts(&inputs)
                .then(|| kernel.run(runtime, &inputs))
                .transpose()?
        } else if query_token_count == 1
            && let Some(kernels) = row_exact_kernels
        {
            let inputs = RowExactOneRowAttentionInputs {
                queries: rotated_queries,
                key_slab,
                value_slab,
                context_length: kv_state.offset_tokens() - 1,
                scale: attention_scale,
            };
            row_exact_one_row_attention_accepts(&inputs)
                .then(|| row_exact_one_row_attention(runtime, kernels, &inputs))
                .transpose()?
        } else {
            None
        }
    } else {
        None
    };
    let attended = match custom_attended {
        Some(attended) => attended,
        None => scaled_dot_product_attention_by_query_length(
            runtime,
            rotated_queries,
            active_keys,
            active_values,
            attention_scale,
            query_token_count,
        )?,
    };
    merge_and_gate_attention_output(
        runtime,
        compiled_elementwise_graphs,
        &attended,
        output_gate,
        batch_size,
        query_token_count,
        query_head_count * head_dim,
    )
}

/// Runs tree full attention using the row-exact matrix-unit kernel when
/// eligible, falling back to masked MLX SDPA otherwise, then applies the
/// compiled sigmoid output gate.
#[allow(clippy::too_many_arguments)]
pub fn apply_tree_sdpa_and_output_gate(
    runtime: &MlxRuntime,
    compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
    row_exact_kernels: Option<&RowExactTreeAttentionKernels>,
    rotated_queries: &MlxArray,
    kv_state: &FullAttentionKeyValueState,
    active_keys: &MlxArray,
    active_values: &MlxArray,
    output_gate: &MlxArray,
    tree_rows: &TreeRows,
    row_chains: &UploadedTreeRowChains,
    context_offset: i32,
    attention_scale: f32,
) -> Result<MlxArray, TextExecutionError> {
    let query_shape = rotated_queries.shape();
    let batch_size = query_shape[0];
    let query_head_count = query_shape[1];
    let row_count = query_shape[2];
    let head_dim = query_shape[3];
    let attended = if let Some(kernels) = row_exact_kernels
        && let (Some(key_slab), Some(value_slab)) = (kv_state.keys_state(), kv_state.values_state())
        && row_exact_tree_attention_accepts(&RowExactTreeAttentionInputs {
            queries: rotated_queries,
            key_slab,
            value_slab,
            context_length: context_offset,
            row_chains,
            scale: attention_scale,
        }) {
        row_exact_tree_attention(
            runtime,
            kernels,
            &RowExactTreeAttentionInputs {
                queries: rotated_queries,
                key_slab,
                value_slab,
                context_length: context_offset,
                row_chains,
                scale: attention_scale,
            },
        )?
    } else {
        let mask = build_additive_tree_mask_array(
            runtime,
            tree_rows,
            context_offset,
            rotated_queries.dtype(),
        )?;
        runtime.masked_scaled_dot_product_attention(
            rotated_queries,
            active_keys,
            active_values,
            attention_scale,
            &mask,
        )?
    };
    Ok(merge_and_gate_attention_output(
        runtime,
        compiled_elementwise_graphs,
        &attended,
        output_gate,
        batch_size,
        row_count,
        query_head_count * head_dim,
    )?)
}

/// Commits `kept_row_positions` into `attention`: for a contiguous prefix `0..k`
/// already written at `context_offset..context_offset + k`, truncating the
/// logical offset avoids two `take_axis` gathers and two full-slab `SliceUpdate`
/// launches; branching commits gather and rewrite in order.
pub fn commit_full_attention_tree_rows(
    runtime: &MlxRuntime,
    attention: &mut FullAttentionKeyValueState,
    rotated_keys: &MlxArray,
    transposed_values: &MlxArray,
    kept_row_positions: &[usize],
    kept_row_indices: &MlxArray,
    context_offset: i32,
) -> Result<bool, TextExecutionError> {
    let is_prefix = is_contiguous_row_prefix(kept_row_positions);
    if let Some(target_offset) = i32::try_from(kept_row_positions.len())
        .ok()
        .filter(|_| is_prefix)
        .and_then(|count| context_offset.checked_add(count))
        .filter(|&end_offset| attention.offset_tokens() >= end_offset)
    {
        attention.truncate_to_offset(target_offset)?;
    } else {
        attention.truncate_to_offset(context_offset)?;
        attention.update_and_fetch(
            runtime,
            &runtime.take_axis(rotated_keys, kept_row_indices, 2)?,
            &runtime.take_axis(transposed_values, kept_row_indices, 2)?,
            context_offset,
        )?;
    }
    Ok(is_prefix)
}

pub fn build_additive_tree_mask_array(
    runtime: &MlxRuntime,
    tree_rows: &TreeRows,
    context_offset: i32,
    activation_dtype: MlxDtype,
) -> Result<MlxArray, TextExecutionError> {
    let row_count = tree_rows.row_count();
    let context_columns = context_offset as usize;
    let total_columns = context_columns + row_count;
    let visibility = tree_rows.ancestor_visibility();
    let mut mask_values = vec![0.0_f32; row_count * total_columns];
    for query_row in 0..row_count {
        for tree_col in 0..row_count {
            if !visibility[query_row * row_count + tree_col] {
                mask_values[query_row * total_columns + context_columns + tree_col] =
                    f32::NEG_INFINITY;
            }
        }
    }
    let float32_mask =
        runtime.array_from_f32(&mask_values, &[row_count as i32, total_columns as i32])?;
    if activation_dtype == MlxDtype::Float32 {
        Ok(float32_mask)
    } else {
        Ok(runtime.astype(&float32_mask, activation_dtype)?)
    }
}
