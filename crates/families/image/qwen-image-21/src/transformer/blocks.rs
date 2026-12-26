//! The Qwen-Image-2.1 single-stream transformer block.
//!
//! Port of `QwenImage21TransformerBlock` with fused Metal QKV split + QK RMSNorm +
//! 3-axis adjacent-pair RoPE + head-major transpose, fused SwiGLU, chained
//! `gated_residual_layer_norm` across sub-blocks and adjacent blocks, and native
//! `astro_image_prefix_key_value_cache` (`Extract` and `Reuse`) support (#3536).

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use crate::QwenImage21EngineError;
use crate::mlx_math::{
    QuantizedLinear, apply_rope, fp32_layer_norm, fp32_rms_norm, fused_attention,
};

use super::fused_kernels::{HeadMajorQkvOutputs, QwenImage21DitKernels, ReuseQkvInputs};
use super::weights::{HEAD_COUNT, HEAD_WIDTH, HIDDEN_WIDTH};

pub(crate) const LAYER_NORM_EPSILON: f32 = 0.000_001;

#[derive(Debug)]
pub(super) struct QwenImage21AttentionWeights {
    pub(super) to_qkv: QuantizedLinear,
    pub(super) to_output: QuantizedLinear,
    pub(super) norm_query: MlxArray,
    pub(super) norm_key: MlxArray,
}

#[derive(Debug)]
pub(super) struct QwenImage21FeedForwardWeights {
    pub(super) gate_layer: QuantizedLinear,
    pub(super) projection: QuantizedLinear,
    pub(super) output: QuantizedLinear,
}

#[derive(Debug)]
pub(super) struct QwenImage21BlockWeights {
    pub(super) attention: QwenImage21AttentionWeights,
    pub(super) feed_forward: QwenImage21FeedForwardWeights,
}

/// One attention call's boundaries: query rows `[start, end)` attending to keys `[0, end)`.
#[derive(Clone, Debug)]
pub(super) struct AttentionSegment {
    pub(super) query_start: usize,
    pub(super) query_end: usize,
    pub(super) key_end: usize,
    pub(super) is_text: bool,
}

/// Whether a block runs the full joint sequence (optionally capturing prefix KV
/// into `astro_image_prefix_key_value_cache`) or reuses stored prefix KV.
pub(super) enum BlockAttentionMode<'cache> {
    JointSequence {
        segments: &'cache [AttentionSegment],
        segment_masks: &'cache [MlxArray],
        capture_prefix_len: Option<usize>,
    },
    ReusePrefix {
        prefix_keys: &'cache MlxArray,
        prefix_values: &'cache MlxArray,
    },
}

/// Shared per-step tensors consumed by every block in the 32-block chain.
pub(super) struct BlockChainContext<'step> {
    pub(super) kernels: &'step QwenImage21DitKernels,
    pub(super) attention_scale: f32,
    pub(super) rope_cos_pairs: &'step MlxArray,
    pub(super) rope_sin_pairs: &'step MlxArray,
    pub(super) attention_one_plus_scale: &'step MlxArray,
    pub(super) attention_gate: &'step MlxArray,
    pub(super) feed_forward_one_plus_scale: &'step MlxArray,
    pub(super) feed_forward_gate: &'step MlxArray,
}

/// Output of one chained block: updated residual, normalized+modulated input for
/// the next block (or output head), and any extracted `(prefix_keys, prefix_values)`.
pub(super) struct ChainedBlockOutput {
    pub(super) hidden_states: MlxArray,
    pub(super) next_modulated_input: MlxArray,
    pub(super) extracted_prefix_kv: Option<(MlxArray, MlxArray)>,
}

/// Initial `fp32_layer_norm(hidden_states) * attention_one_plus_scale` entering Block 0.
pub(super) fn modulate_initial_layer_norm(
    runtime: &MlxRuntime,
    kernels: &QwenImage21DitKernels,
    hidden_states: &MlxArray,
    one_plus_scale: &MlxArray,
) -> Result<MlxArray, QwenImage21EngineError> {
    if kernels.is_metal_available() {
        return kernels.modulated_layer_norm(runtime, hidden_states, one_plus_scale);
    }
    let normalized = fp32_layer_norm(runtime, hidden_states, LAYER_NORM_EPSILON)?;
    Ok(runtime.multiply(&normalized, one_plus_scale)?)
}

/// Runs one block from its pre-normalized `modulated_attention_input` and fuses
/// the outgoing gated residual directly into `next_one_plus_scale`'s LayerNorm.
pub(super) fn forward_chained_block(
    runtime: &MlxRuntime,
    weights: &QwenImage21BlockWeights,
    hidden_states: &MlxArray,
    modulated_attention_input: &MlxArray,
    next_one_plus_scale: &MlxArray,
    mode: BlockAttentionMode<'_>,
    context: &BlockChainContext<'_>,
) -> Result<ChainedBlockOutput, QwenImage21EngineError> {
    let (attention_output, extracted_prefix_kv) = forward_attention(
        runtime,
        &weights.attention,
        modulated_attention_input,
        mode,
        context,
    )?;
    let (hidden_after_attention, modulated_mlp_input) = apply_gated_residual_and_norm(
        runtime,
        context.kernels,
        hidden_states,
        &attention_output,
        context.attention_gate,
        context.feed_forward_one_plus_scale,
    )?;
    let feed_forward_output = forward_feed_forward(
        runtime,
        context.kernels,
        &weights.feed_forward,
        &modulated_mlp_input,
    )?;
    let (updated_hidden, next_modulated_input) = apply_gated_residual_and_norm(
        runtime,
        context.kernels,
        &hidden_after_attention,
        &feed_forward_output,
        context.feed_forward_gate,
        next_one_plus_scale,
    )?;
    Ok(ChainedBlockOutput {
        hidden_states: updated_hidden,
        next_modulated_input,
        extracted_prefix_kv,
    })
}

/// Self-contained single-block forward for isolated single-block profiling jobs.
pub(super) fn forward_single_block_standalone(
    runtime: &MlxRuntime,
    weights: &QwenImage21BlockWeights,
    hidden_states: &MlxArray,
    mode: BlockAttentionMode<'_>,
    context: &BlockChainContext<'_>,
) -> Result<MlxArray, QwenImage21EngineError> {
    let modulated_attention = modulate_initial_layer_norm(
        runtime,
        context.kernels,
        hidden_states,
        context.attention_one_plus_scale,
    )?;
    let chained = forward_chained_block(
        runtime,
        weights,
        hidden_states,
        &modulated_attention,
        context.attention_one_plus_scale,
        mode,
        context,
    )?;
    Ok(chained.hidden_states)
}

fn apply_gated_residual_and_norm(
    runtime: &MlxRuntime,
    kernels: &QwenImage21DitKernels,
    residual: &MlxArray,
    branch_output: &MlxArray,
    gate: &MlxArray,
    next_one_plus_scale: &MlxArray,
) -> Result<(MlxArray, MlxArray), QwenImage21EngineError> {
    if kernels.is_metal_available() {
        return kernels.gated_residual_layer_norm(
            runtime,
            residual,
            branch_output,
            gate,
            next_one_plus_scale,
        );
    }
    let gated = runtime.multiply(branch_output, gate)?;
    let updated_residual = runtime.add(residual, &gated)?;
    let normalized = fp32_layer_norm(runtime, &updated_residual, LAYER_NORM_EPSILON)?;
    let modulated_norm = runtime.multiply(&normalized, next_one_plus_scale)?;
    Ok((updated_residual, modulated_norm))
}

fn forward_attention(
    runtime: &MlxRuntime,
    weights: &QwenImage21AttentionWeights,
    modulated: &MlxArray,
    mode: BlockAttentionMode<'_>,
    context: &BlockChainContext<'_>,
) -> Result<(MlxArray, Option<(MlxArray, MlxArray)>), QwenImage21EngineError> {
    let combined_qkv = weights.to_qkv.forward(runtime, modulated)?;
    match mode {
        BlockAttentionMode::ReusePrefix {
            prefix_keys,
            prefix_values,
        } => {
            let output = forward_reuse_attention(
                runtime,
                weights,
                modulated,
                &combined_qkv,
                prefix_keys,
                prefix_values,
                context,
            )?;
            Ok((output, None))
        }
        BlockAttentionMode::JointSequence {
            segments,
            segment_masks,
            capture_prefix_len,
        } => forward_joint_attention(
            runtime,
            weights,
            modulated,
            &combined_qkv,
            segments,
            segment_masks,
            capture_prefix_len,
            context,
        ),
    }
}

fn forward_reuse_attention(
    runtime: &MlxRuntime,
    weights: &QwenImage21AttentionWeights,
    modulated: &MlxArray,
    combined_qkv: &MlxArray,
    prefix_keys: &MlxArray,
    prefix_values: &MlxArray,
    context: &BlockChainContext<'_>,
) -> Result<MlxArray, QwenImage21EngineError> {
    let qkv = compute_reuse_qkv(
        runtime,
        context,
        weights,
        combined_qkv,
        prefix_keys,
        prefix_values,
    )?;
    let attended_heads = fused_attention(
        runtime,
        &qkv.rotated_queries,
        &qkv.keys,
        &qkv.values,
        context.attention_scale,
    )?;
    project_attended_heads(runtime, weights, modulated, &attended_heads)
}

#[allow(clippy::too_many_arguments)]
fn forward_joint_attention(
    runtime: &MlxRuntime,
    weights: &QwenImage21AttentionWeights,
    modulated: &MlxArray,
    combined_qkv: &MlxArray,
    segments: &[AttentionSegment],
    segment_masks: &[MlxArray],
    capture_prefix_len: Option<usize>,
    context: &BlockChainContext<'_>,
) -> Result<(MlxArray, Option<(MlxArray, MlxArray)>), QwenImage21EngineError> {
    let batch = modulated.shape()[0];
    let qkv = compute_extract_qkv(runtime, context, weights, combined_qkv)?;
    let extracted_prefix_kv = match capture_prefix_len {
        Some(prefix_len) => Some(slice_contiguous_prefix_kv(
            runtime,
            &qkv.keys,
            &qkv.values,
            batch,
            prefix_len as i32,
        )?),
        None => None,
    };
    let attended_heads = head_major_segment_attention(
        runtime,
        &qkv,
        segments,
        segment_masks,
        context.attention_scale,
    )?;
    let projected = project_attended_heads(runtime, weights, modulated, &attended_heads)?;
    Ok((projected, extracted_prefix_kv))
}

fn project_attended_heads(
    runtime: &MlxRuntime,
    weights: &QwenImage21AttentionWeights,
    modulated: &MlxArray,
    attended_heads: &MlxArray,
) -> Result<MlxArray, QwenImage21EngineError> {
    let shape = modulated.shape();
    let attended_tokens = runtime.transpose_axes(attended_heads, &[0, 2, 1, 3])?;
    let attended_flat =
        runtime.reshape(&attended_tokens, &[shape[0], shape[1], HIDDEN_WIDTH as i32])?;
    weights.to_output.forward(runtime, &attended_flat)
}

fn slice_contiguous_prefix_kv(
    runtime: &MlxRuntime,
    keys: &MlxArray,
    values: &MlxArray,
    batch: i32,
    prefix_len: i32,
) -> Result<(MlxArray, MlxArray), QwenImage21EngineError> {
    let stop = [batch, HEAD_COUNT as i32, prefix_len, HEAD_WIDTH as i32];
    let prefix_k_view = runtime.slice(keys, &[0, 0, 0, 0], &stop, &[1, 1, 1, 1])?;
    let prefix_v_view = runtime.slice(values, &[0, 0, 0, 0], &stop, &[1, 1, 1, 1])?;
    // Materializing compact contiguous `[B, 32, P, 128]` prefix buffers (~768 KiB)
    // lets Step 0's full `[B, 32, P+T, 128]` KV buffers release immediately rather
    // than staying pinned across all 39 Reuse steps.
    Ok((
        runtime.build_contiguous_row_major_copy(&prefix_k_view)?,
        runtime.build_contiguous_row_major_copy(&prefix_v_view)?,
    ))
}

fn head_major_segment_attention(
    runtime: &MlxRuntime,
    qkv: &HeadMajorQkvOutputs,
    segments: &[AttentionSegment],
    segment_masks: &[MlxArray],
    attention_scale: f32,
) -> Result<MlxArray, QwenImage21EngineError> {
    let q_shape = qkv.rotated_queries.shape();
    let (batch, heads, total_tokens, width) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let mut outputs = Vec::with_capacity(segments.len() + 1);

    for (segment, mask) in segments.iter().zip(segment_masks.iter()) {
        outputs.push(attend_prefix_segment(
            runtime,
            qkv,
            segment,
            mask,
            [batch, heads, width],
            attention_scale,
        )?);
    }

    let target_start = target_query_start(segments);
    let target_q = runtime.slice(
        &qkv.rotated_queries,
        &[0, 0, target_start, 0],
        &[batch, heads, total_tokens, width],
        &[1, 1, 1, 1],
    )?;
    outputs.push(fused_attention(
        runtime,
        &target_q,
        &qkv.keys,
        &qkv.values,
        attention_scale,
    )?);

    if outputs.len() == 1 {
        return Ok(outputs.pop().expect("checked single segment output"));
    }
    let output_refs: Vec<&MlxArray> = outputs.iter().collect();
    Ok(runtime.concatenate_axis(&output_refs, 2)?)
}

fn attend_prefix_segment(
    runtime: &MlxRuntime,
    qkv: &HeadMajorQkvOutputs,
    segment: &AttentionSegment,
    mask: &MlxArray,
    [batch, heads, width]: [i32; 3],
    attention_scale: f32,
) -> Result<MlxArray, QwenImage21EngineError> {
    let (q_start, q_end, k_end) = (
        segment.query_start as i32,
        segment.query_end as i32,
        segment.key_end as i32,
    );
    let seg_q = runtime.slice(
        &qkv.rotated_queries,
        &[0, 0, q_start, 0],
        &[batch, heads, q_end, width],
        &[1, 1, 1, 1],
    )?;
    let seg_k = runtime.slice(
        &qkv.keys,
        &[0, 0, 0, 0],
        &[batch, heads, k_end, width],
        &[1, 1, 1, 1],
    )?;
    let seg_v = runtime.slice(
        &qkv.values,
        &[0, 0, 0, 0],
        &[batch, heads, k_end, width],
        &[1, 1, 1, 1],
    )?;
    if segment.is_text && q_start == 0 && q_end == k_end {
        Ok(runtime.causal_scaled_dot_product_attention(&seg_q, &seg_k, &seg_v, attention_scale)?)
    } else if segment.is_text {
        Ok(runtime.masked_scaled_dot_product_attention(
            &seg_q,
            &seg_k,
            &seg_v,
            attention_scale,
            mask,
        )?)
    } else {
        fused_attention(runtime, &seg_q, &seg_k, &seg_v, attention_scale)
    }
}

fn compute_extract_qkv(
    runtime: &MlxRuntime,
    context: &BlockChainContext<'_>,
    weights: &QwenImage21AttentionWeights,
    combined_qkv: &MlxArray,
) -> Result<HeadMajorQkvOutputs, QwenImage21EngineError> {
    if context.kernels.is_metal_available() {
        return context.kernels.qkv_norm_rope_extract(
            runtime,
            combined_qkv,
            &weights.norm_query,
            &weights.norm_key,
            context.rope_cos_pairs,
            context.rope_sin_pairs,
        );
    }
    composed_extract_qkv_fallback(runtime, context, weights, combined_qkv)
}

fn compute_reuse_qkv(
    runtime: &MlxRuntime,
    context: &BlockChainContext<'_>,
    weights: &QwenImage21AttentionWeights,
    combined_qkv: &MlxArray,
    prefix_keys: &MlxArray,
    prefix_values: &MlxArray,
) -> Result<HeadMajorQkvOutputs, QwenImage21EngineError> {
    if context.kernels.is_metal_available() {
        return context.kernels.qkv_norm_rope_reuse(
            runtime,
            &ReuseQkvInputs {
                combined_qkv,
                prefix_keys,
                prefix_values,
                norm_query: &weights.norm_query,
                norm_key: &weights.norm_key,
                rope_cos_pairs: context.rope_cos_pairs,
                rope_sin_pairs: context.rope_sin_pairs,
            },
        );
    }
    let target_qkv = composed_extract_qkv_fallback(runtime, context, weights, combined_qkv)?;
    Ok(HeadMajorQkvOutputs {
        rotated_queries: target_qkv.rotated_queries,
        keys: runtime.concatenate_axis(&[prefix_keys, &target_qkv.keys], 2)?,
        values: runtime.concatenate_axis(&[prefix_values, &target_qkv.values], 2)?,
    })
}

fn composed_extract_qkv_fallback(
    runtime: &MlxRuntime,
    context: &BlockChainContext<'_>,
    weights: &QwenImage21AttentionWeights,
    combined_qkv: &MlxArray,
) -> Result<HeadMajorQkvOutputs, QwenImage21EngineError> {
    composed_extract_qkv_tensors(
        runtime,
        combined_qkv,
        &weights.norm_query,
        &weights.norm_key,
        context.rope_cos_pairs,
        context.rope_sin_pairs,
    )
}

pub(crate) fn composed_extract_qkv_tensors(
    runtime: &MlxRuntime,
    combined_qkv: &MlxArray,
    norm_query: &MlxArray,
    norm_key: &MlxArray,
    rope_cos_pairs: &MlxArray,
    rope_sin_pairs: &MlxArray,
) -> Result<HeadMajorQkvOutputs, QwenImage21EngineError> {
    let (q_heads, k_heads, v_heads) =
        split_and_norm_qkv_heads(runtime, combined_qkv, norm_query, norm_key)?;
    let cos_full = runtime.repeat_axis(rope_cos_pairs, 2, 1)?;
    let sin_full = runtime.repeat_axis(rope_sin_pairs, 2, 1)?;
    let q_rot = apply_rope(runtime, &q_heads, &cos_full, &sin_full)?;
    let k_rot = apply_rope(runtime, &k_heads, &cos_full, &sin_full)?;
    Ok(HeadMajorQkvOutputs {
        rotated_queries: runtime.transpose_axes(&q_rot, &[0, 2, 1, 3])?,
        keys: runtime.transpose_axes(&k_rot, &[0, 2, 1, 3])?,
        values: runtime.transpose_axes(&v_heads, &[0, 2, 1, 3])?,
    })
}

fn split_and_norm_qkv_heads(
    runtime: &MlxRuntime,
    combined_qkv: &MlxArray,
    norm_query: &MlxArray,
    norm_key: &MlxArray,
) -> Result<(MlxArray, MlxArray, MlxArray), QwenImage21EngineError> {
    let shape = combined_qkv.shape();
    let (batch, seq_len) = (shape[0], shape[1]);
    let hidden = HIDDEN_WIDTH as i32;
    let head_shape = [batch, seq_len, HEAD_COUNT as i32, HEAD_WIDTH as i32];
    let q_flat = runtime.slice(
        combined_qkv,
        &[0, 0, 0],
        &[batch, seq_len, hidden],
        &[1, 1, 1],
    )?;
    let k_flat = runtime.slice(
        combined_qkv,
        &[0, 0, hidden],
        &[batch, seq_len, 2 * hidden],
        &[1, 1, 1],
    )?;
    let v_flat = runtime.slice(
        combined_qkv,
        &[0, 0, 2 * hidden],
        &[batch, seq_len, 3 * hidden],
        &[1, 1, 1],
    )?;
    let q_heads = fp32_rms_norm(
        runtime,
        &runtime.reshape(&q_flat, &head_shape)?,
        norm_query,
        LAYER_NORM_EPSILON,
    )?;
    let k_heads = fp32_rms_norm(
        runtime,
        &runtime.reshape(&k_flat, &head_shape)?,
        norm_key,
        LAYER_NORM_EPSILON,
    )?;
    Ok((q_heads, k_heads, runtime.reshape(&v_flat, &head_shape)?))
}

fn target_query_start(segments: &[AttentionSegment]) -> i32 {
    match segments.last() {
        Some(last_segment) => last_segment.query_end as i32,
        None => 0,
    }
}

fn forward_feed_forward(
    runtime: &MlxRuntime,
    kernels: &QwenImage21DitKernels,
    weights: &QwenImage21FeedForwardWeights,
    modulated: &MlxArray,
) -> Result<MlxArray, QwenImage21EngineError> {
    let gated = weights.gate_layer.forward(runtime, modulated)?;
    let projected = weights.projection.forward(runtime, modulated)?;
    let combined = if kernels.is_metal_available() {
        kernels.swiglu(runtime, &gated, &projected)?
    } else {
        let activated = runtime.silu(&gated)?;
        runtime.multiply(&activated, &projected)?
    };
    weights.output.forward(runtime, &combined)
}

#[cfg(test)]
#[path = "blocks_tests.rs"]
mod blocks_tests;
