//! Full-attention forward passes (serving KV-cached and empty-state batched)
//! matching `qwen-model-core` arithmetic bit-for-bit.

use engine_core::astro_decoder_state_cache::FullAttentionKeyValueState;
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxDtype};
use qwen_format::configuration::Qwen3_5Config;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::execution_error::TextExecutionError;

use super::layer_additions::{DenseLayerAdditions, project_with_optional_add_on, slice_last_axis};
use super::weights::DenseFullAttentionWeights;

struct ProjectedAttentionInputs {
    rotated_queries: MlxArray,
    rotated_keys: MlxArray,
    transposed_values: MlxArray,
    output_gate: MlxArray,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn forward_full_attention_serving(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
    layer_additions: Option<&DenseLayerAdditions>,
    normalized_input: &MlxArray,
    token_count: i32,
    rope_offset_tokens: i32,
    weights: &DenseFullAttentionWeights,
    kv_state: &mut FullAttentionKeyValueState,
) -> Result<MlxArray, TextExecutionError> {
    let inputs = project_and_rotate(
        runtime,
        config,
        layer_additions,
        normalized_input,
        token_count,
        rope_offset_tokens,
        weights,
    )?;
    let (active_keys, active_values) = kv_state.update_and_fetch(
        runtime,
        &inputs.rotated_keys,
        &inputs.transposed_values,
        rope_offset_tokens,
    )?;
    attend_gate_and_project(
        runtime,
        config,
        compiled_elementwise_graphs,
        layer_additions,
        &inputs.rotated_queries,
        &active_keys,
        &active_values,
        &inputs.output_gate,
        weights,
    )
}

pub(super) fn forward_full_attention_empty_state(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
    layer_additions: Option<&DenseLayerAdditions>,
    normalized_input: &MlxArray,
    token_count: i32,
    weights: &DenseFullAttentionWeights,
) -> Result<MlxArray, TextExecutionError> {
    let inputs = project_and_rotate(
        runtime,
        config,
        layer_additions,
        normalized_input,
        token_count,
        0,
        weights,
    )?;
    attend_gate_and_project(
        runtime,
        config,
        compiled_elementwise_graphs,
        layer_additions,
        &inputs.rotated_queries,
        &inputs.rotated_keys,
        &inputs.transposed_values,
        &inputs.output_gate,
        weights,
    )
}

fn project_and_rotate(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    layer_additions: Option<&DenseLayerAdditions>,
    normalized_input: &MlxArray,
    token_count: i32,
    rope_offset_tokens: i32,
    weights: &DenseFullAttentionWeights,
) -> Result<ProjectedAttentionInputs, TextExecutionError> {
    let query_heads = config.query_head_count() as i32;
    let kv_heads = config.key_value_head_count() as i32;
    let head_dim = config.head_dimension() as i32;
    let rotary_dim = config.rotary_dimension() as i32;
    let rope_theta = f32::from_bits(config.rope_theta_bits());
    let rms_norm_epsilon = f32::from_bits(config.rms_norm_epsilon_bits());

    let (queries, output_gate) = project_query_and_gate(
        runtime,
        layer_additions,
        normalized_input,
        token_count,
        query_heads,
        head_dim,
        &weights.q_proj,
    )?;

    let raw_keys =
        project_with_optional_add_on(runtime, layer_additions, normalized_input, &weights.k_proj)?;
    let keys = runtime.reshape(&raw_keys, &[-1, token_count, kv_heads, head_dim])?;
    let raw_values =
        project_with_optional_add_on(runtime, layer_additions, normalized_input, &weights.v_proj)?;
    let values = runtime.reshape(&raw_values, &[-1, token_count, kv_heads, head_dim])?;

    let normalized_queries =
        runtime.rms_norm(&queries, &weights.q_norm_weight, rms_norm_epsilon)?;
    let normalized_keys = runtime.rms_norm(&keys, &weights.k_norm_weight, rms_norm_epsilon)?;
    let transposed_queries = runtime.transpose_axes(&normalized_queries, &[0, 2, 1, 3])?;
    let transposed_keys = runtime.transpose_axes(&normalized_keys, &[0, 2, 1, 3])?;
    let transposed_values = runtime.transpose_axes(&values, &[0, 2, 1, 3])?;
    let rotated_queries = runtime.rope(
        &transposed_queries,
        rotary_dim,
        rope_theta,
        rope_offset_tokens,
    )?;
    let rotated_keys =
        runtime.rope(&transposed_keys, rotary_dim, rope_theta, rope_offset_tokens)?;
    Ok(ProjectedAttentionInputs {
        rotated_queries,
        rotated_keys,
        transposed_values,
        output_gate,
    })
}

#[allow(clippy::too_many_arguments)]
fn project_query_and_gate(
    runtime: &MlxRuntime,
    layer_additions: Option<&DenseLayerAdditions>,
    normalized_input: &MlxArray,
    token_count: i32,
    query_heads: i32,
    head_dim: i32,
    q_proj: &super::weights::DenseProjection,
) -> Result<(MlxArray, MlxArray), TextExecutionError> {
    let query_and_gate =
        project_with_optional_add_on(runtime, layer_additions, normalized_input, q_proj)?;
    let query_and_gate = runtime.reshape(
        &query_and_gate,
        &[-1, token_count, query_heads, head_dim * 2],
    )?;
    let queries = slice_last_axis(runtime, &query_and_gate, 0, head_dim)?;
    let output_gate = slice_last_axis(runtime, &query_and_gate, head_dim, head_dim * 2)?;
    let output_gate = runtime.reshape(&output_gate, &[-1, token_count, query_heads * head_dim])?;
    Ok((queries, output_gate))
}

#[allow(clippy::too_many_arguments)]
fn attend_gate_and_project(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
    layer_additions: Option<&DenseLayerAdditions>,
    rotated_queries: &MlxArray,
    active_keys: &MlxArray,
    active_values: &MlxArray,
    output_gate: &MlxArray,
    weights: &DenseFullAttentionWeights,
) -> Result<MlxArray, TextExecutionError> {
    let query_shape = rotated_queries.shape();
    let batch_size = query_shape[0];
    let query_token_count = query_shape[2];
    let output_width = query_shape[1] * query_shape[3];
    let attention_scale = (config.head_dimension() as f32).sqrt().recip();
    let use_plain_ops = layer_additions
        .and_then(|additions| additions.differentiable_recurrence.as_ref())
        .is_some();
    let attended = if use_plain_ops {
        plain_operation_attention(
            runtime,
            rotated_queries,
            active_keys,
            active_values,
            attention_scale,
        )?
    } else if query_token_count > 1 {
        runtime.causal_scaled_dot_product_attention(
            rotated_queries,
            active_keys,
            active_values,
            attention_scale,
        )?
    } else {
        runtime.scaled_dot_product_attention(
            rotated_queries,
            active_keys,
            active_values,
            attention_scale,
        )?
    };
    let transposed = runtime.transpose_axes(&attended, &[0, 2, 1, 3])?;
    let merged = runtime.reshape(&transposed, &[batch_size, query_token_count, output_width])?;
    let gated = runtime.apply_compiled_attention_output_gate(
        compiled_elementwise_graphs,
        &merged,
        output_gate,
    )?;
    project_with_optional_add_on(runtime, layer_additions, &gated, &weights.o_proj)
}

/// `softmax(Q·Kᵀ · scale + causal mask) · V` in float32 plain ops so MLX
/// differentiates short query runs that would otherwise pick its vector
/// attention kernel without a backward pass.
fn plain_operation_attention(
    runtime: &MlxRuntime,
    rotated_queries: &MlxArray,
    active_keys: &MlxArray,
    active_values: &MlxArray,
    attention_scale: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    let group_size = rotated_queries.shape()[1] / active_keys.shape()[1];
    let grouped_keys = expand_heads_f32(runtime, active_keys, group_size)?;
    let grouped_values = expand_heads_f32(runtime, active_values, group_size)?;
    let scores = scaled_attention_scores(runtime, rotated_queries, &grouped_keys, attention_scale)?;
    let causal_mask =
        build_causal_mask(runtime, rotated_queries.shape()[2], active_keys.shape()[2])?;
    let weights = runtime.softmax_axis(&runtime.add(&scores, &causal_mask)?, -1)?;
    Ok(runtime.astype(
        &runtime.matmul(&weights, &grouped_values)?,
        rotated_queries.dtype(),
    )?)
}

fn expand_heads_f32(
    runtime: &MlxRuntime,
    heads: &MlxArray,
    group_size: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let heads_f32 = runtime.astype(heads, MlxDtype::Float32)?;
    Ok(runtime.repeat_axis(&heads_f32, group_size, 1)?)
}

fn scaled_attention_scores(
    runtime: &MlxRuntime,
    queries: &MlxArray,
    grouped_keys: &MlxArray,
    attention_scale: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    let queries_f32 = runtime.astype(queries, MlxDtype::Float32)?;
    let keys_t = runtime.transpose_axes(grouped_keys, &[0, 1, 3, 2])?;
    let raw_scores = runtime.matmul(&queries_f32, &keys_t)?;
    Ok(runtime.multiply_scalar(&raw_scores, attention_scale)?)
}

fn build_causal_mask(
    runtime: &MlxRuntime,
    query_token_count: i32,
    key_token_count: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let first_query_position = key_token_count - query_token_count;
    let mut mask_values = vec![0.0_f32; (query_token_count * key_token_count) as usize];
    for query_index in 0..query_token_count {
        for key_index in (first_query_position + query_index + 1)..key_token_count {
            mask_values[(query_index * key_token_count + key_index) as usize] = f32::NEG_INFINITY;
        }
    }
    Ok(runtime.array_from_f32(&mask_values, &[query_token_count, key_token_count])?)
}
