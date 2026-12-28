//! Qwen4 grouped-query causal full-attention execution (stateful KV cache + differentiable plain ops).

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;

use crate::error::Qwen4NgramCompilerError;
use crate::forward::norms_and_lanes::{grouped_rms_norm, slice_last_axis};
use crate::weights::FullAttentionWeights;

/// Append-only K/V cache for one full-attention layer (`[1, kv_heads, past_tokens, head_dim]`).
#[derive(Default)]
pub struct FullAttentionKvCache {
    pub keys: Option<MlxArray>,
    pub values: Option<MlxArray>,
    pub cached_tokens: i32,
}

impl FullAttentionKvCache {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            keys: None,
            values: None,
            cached_tokens: 0,
        }
    }
}

/// Runs stateful full attention with KV cache update and fused SDPA.
pub fn forward_full_attention_stateful(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &FullAttentionWeights,
    block_input: &MlxArray,
    kv_cache: &mut FullAttentionKvCache,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let rope_offset = kv_cache.cached_tokens;
    let (rot_q, rot_k, trans_v, out_gate) =
        project_and_rotate_qkv(context, config, weights, block_input, rope_offset)?;
    let new_tokens = block_input.shape()[1];
    let (active_k, active_v) = match (kv_cache.keys.take(), kv_cache.values.take()) {
        (Some(prev_k), Some(prev_v)) => (
            context.concatenate_axis(&[&prev_k, &rot_k], 2)?,
            context.concatenate_axis(&[&prev_v, &trans_v], 2)?,
        ),
        _ => (rot_k, trans_v),
    };
    kv_cache.cached_tokens += new_tokens;
    let scale = (config.head_dimension as f32).sqrt().recip();
    let attended = if new_tokens > 1 {
        context.causal_scaled_dot_product_attention(&rot_q, &active_k, &active_v, scale)?
    } else {
        context.scaled_dot_product_attention(&rot_q, &active_k, &active_v, scale)?
    };
    kv_cache.keys = Some(active_k);
    kv_cache.values = Some(active_v);
    epilogue_attention_gate(context, config, weights, &attended, &out_gate, new_tokens)
}

/// Differentiable empty-state causal attention in plain MLX ops so `value_and_grad` traces cleanly.
pub fn forward_full_attention_empty_state(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &FullAttentionWeights,
    block_input: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let token_count = block_input.shape()[1];
    let (rot_q, rot_k, trans_v, out_gate) =
        project_and_rotate_qkv(context, config, weights, block_input, 0)?;
    let scale = (config.head_dimension as f32).sqrt().recip();
    let attended = plain_causal_attention(context, &rot_q, &rot_k, &trans_v, scale)?;
    epilogue_attention_gate(context, config, weights, &attended, &out_gate, token_count)
}

fn project_and_rotate_qkv(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &FullAttentionWeights,
    block_input: &MlxArray,
    rope_offset: i32,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let (raw_q, raw_k, raw_v, out_gate) =
        project_raw_qkv_and_gate(context, config, weights, block_input)?;
    let head_dim = config.head_dimension as i32;
    let eps = f32::from_bits(config.rms_norm_epsilon_bits);
    let norm_q = grouped_rms_norm(context, &raw_q, &weights.q_norm_scale, head_dim, eps)?;
    let norm_k = grouped_rms_norm(context, &raw_k, &weights.k_norm_scale, head_dim, eps)?;
    let q_head_first = context.transpose_axes(&norm_q, &[0, 2, 1, 3])?;
    let k_head_first = context.transpose_axes(&norm_k, &[0, 2, 1, 3])?;
    let v_head_first = context.transpose_axes(&raw_v, &[0, 2, 1, 3])?;
    let rotary_dim = config.rotary_dimension as i32;
    let rope_theta = f32::from_bits(config.rope_theta_bits);
    let rot_q = context.rope(&q_head_first, rotary_dim, rope_theta, rope_offset)?;
    let rot_k = context.rope(&k_head_first, rotary_dim, rope_theta, rope_offset)?;
    Ok((rot_q, rot_k, v_head_first, out_gate))
}

fn project_raw_qkv_and_gate(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &FullAttentionWeights,
    block_input: &MlxArray,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let batch_size = block_input.shape()[0];
    let token_count = block_input.shape()[1];
    let q_heads = config.query_head_count as i32;
    let kv_heads = config.key_value_head_count as i32;
    let head_dim = config.head_dimension as i32;
    let raw_q_gate = context.reshape(
        &weights.q_proj.apply(context, block_input)?,
        &[batch_size, token_count, q_heads, head_dim * 2],
    )?;
    let raw_q = slice_last_axis(context, &raw_q_gate, 0, head_dim)?;
    let out_gate = context.reshape(
        &slice_last_axis(context, &raw_q_gate, head_dim, head_dim * 2)?,
        &[batch_size, token_count, q_heads * head_dim],
    )?;
    let raw_k = context.reshape(
        &weights.k_proj.apply(context, block_input)?,
        &[batch_size, token_count, kv_heads, head_dim],
    )?;
    let raw_v = context.reshape(
        &weights.v_proj.apply(context, block_input)?,
        &[batch_size, token_count, kv_heads, head_dim],
    )?;
    Ok((raw_q, raw_k, raw_v, out_gate))
}

fn plain_causal_attention(
    context: &MlxBindingsContext,
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    scale: f32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let group_size = queries.shape()[1] / keys.shape()[1];
    let q_len = queries.shape()[2];
    let k_len = keys.shape()[2];
    let q_f32 = context.astype(queries, MlxDtype::Float32)?;
    let k_rep = context.repeat_axis(&context.astype(keys, MlxDtype::Float32)?, group_size, 1)?;
    let v_rep = context.repeat_axis(&context.astype(values, MlxDtype::Float32)?, group_size, 1)?;
    let k_t = context.transpose_axes(&k_rep, &[0, 1, 3, 2])?;
    let scores = context.multiply_scalar(&context.matmul(&q_f32, &k_t)?, scale)?;
    let mask = build_causal_additive_mask(q_len, k_len)?;
    let weights = context.softmax_axis(&context.add(&scores, &mask)?, -1)?;
    let attended_f32 = context.matmul(&weights, &v_rep)?;
    Ok(context.astype(&attended_f32, queries.dtype())?)
}

fn build_causal_additive_mask(q_len: i32, k_len: i32) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let first_q = k_len - q_len;
    let mut mask = vec![0.0_f32; (q_len * k_len) as usize];
    for q_index in 0..q_len {
        for k_index in (first_q + q_index + 1)..k_len {
            mask[(q_index * k_len + k_index) as usize] = -1e9_f32;
        }
    }
    Ok(MlxArray::from_f32(&mask, &[q_len, k_len])?)
}

fn epilogue_attention_gate(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &FullAttentionWeights,
    attended: &MlxArray,
    out_gate: &MlxArray,
    token_count: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let batch_size = attended.shape()[0];
    let out_dim = (config.query_head_count * config.head_dimension) as i32;
    let token_major = context.transpose_axes(attended, &[0, 2, 1, 3])?;
    let flat = context.reshape(&token_major, &[batch_size, token_count, out_dim])?;
    let gated = context.multiply(&flat, &context.sigmoid(out_gate)?)?;
    weights.o_proj.apply(context, &gated)
}
