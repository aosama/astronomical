//! One Qwen3-VL decoder layer using fused MLX fast primitives (`rms_norm`,
//! `rope`, native-GQA `causal_scaled_dot_product_attention`, and compiled
//! SwiGLU, issue #3536).

use mlx_bridge::{MlxArray, MlxCompiledSwiGlu};
use runtime_integration::MlxRuntime;

use crate::QwenImage21EngineError;

use super::weights::{
    HEAD_WIDTH, KEY_VALUE_HEAD_COUNT, QUERY_HEAD_COUNT, QwenImage21TextEncoderLayerWeights,
};

pub(super) const RMS_NORM_EPSILON: f32 = 0.000_001;
const ROPE_THETA: f32 = 5_000_000.0;

pub(super) struct EncoderBlockContext<'context> {
    pub(super) attention_scale: f32,
    pub(super) compiled_swiglu: &'context MlxCompiledSwiGlu,
}

pub(super) fn forward_layer(
    runtime: &MlxRuntime,
    weights: &QwenImage21TextEncoderLayerWeights,
    hidden_states: &MlxArray,
    context: &EncoderBlockContext<'_>,
) -> Result<MlxArray, QwenImage21EngineError> {
    let normalized = runtime.rms_norm(hidden_states, &weights.input_layernorm, RMS_NORM_EPSILON)?;
    let attention_output = forward_attention(runtime, weights, &normalized, context)?;
    let hidden_after_attention = runtime.add(hidden_states, &attention_output)?;

    let normalized_mlp = runtime.rms_norm(
        &hidden_after_attention,
        &weights.post_attention_layernorm,
        RMS_NORM_EPSILON,
    )?;
    let feed_forward_output =
        forward_feed_forward(runtime, weights, &normalized_mlp, context.compiled_swiglu)?;
    Ok(runtime.add(&hidden_after_attention, &feed_forward_output)?)
}

fn forward_attention(
    runtime: &MlxRuntime,
    weights: &QwenImage21TextEncoderLayerWeights,
    normalized: &MlxArray,
    context: &EncoderBlockContext<'_>,
) -> Result<MlxArray, QwenImage21EngineError> {
    let shape = normalized.shape();
    let (batch, sequence_length) = (shape[0], shape[1]);

    let queries = weights.query.forward(runtime, normalized)?;
    let keys = weights.key.forward(runtime, normalized)?;
    let values = weights.value.forward(runtime, normalized)?;

    let query_heads = runtime.reshape(
        &queries,
        &[
            batch,
            sequence_length,
            QUERY_HEAD_COUNT as i32,
            HEAD_WIDTH as i32,
        ],
    )?;
    let key_heads = runtime.reshape(
        &keys,
        &[
            batch,
            sequence_length,
            KEY_VALUE_HEAD_COUNT as i32,
            HEAD_WIDTH as i32,
        ],
    )?;
    let value_heads = runtime.reshape(
        &values,
        &[
            batch,
            sequence_length,
            KEY_VALUE_HEAD_COUNT as i32,
            HEAD_WIDTH as i32,
        ],
    )?;

    let query_heads = runtime.rms_norm(&query_heads, &weights.query_norm, RMS_NORM_EPSILON)?;
    let key_heads = runtime.rms_norm(&key_heads, &weights.key_norm, RMS_NORM_EPSILON)?;

    let query_heads = runtime.transpose_axes(&query_heads, &[0, 2, 1, 3])?;
    let key_heads = runtime.transpose_axes(&key_heads, &[0, 2, 1, 3])?;
    let value_heads = runtime.transpose_axes(&value_heads, &[0, 2, 1, 3])?;

    let query_heads = runtime.rope(&query_heads, HEAD_WIDTH as i32, ROPE_THETA, 0)?;
    let key_heads = runtime.rope(&key_heads, HEAD_WIDTH as i32, ROPE_THETA, 0)?;

    // Native GQA causal SDPA executes in one fused Metal kernel without repeating KV heads 4x.
    let attended = runtime.causal_scaled_dot_product_attention(
        &query_heads,
        &key_heads,
        &value_heads,
        context.attention_scale,
    )?;
    let attended_tokens = runtime.transpose_axes(&attended, &[0, 2, 1, 3])?;
    let attended_flat = runtime.reshape(
        &attended_tokens,
        &[
            batch,
            sequence_length,
            (QUERY_HEAD_COUNT * HEAD_WIDTH) as i32,
        ],
    )?;
    weights.output.forward(runtime, &attended_flat)
}

fn forward_feed_forward(
    runtime: &MlxRuntime,
    weights: &QwenImage21TextEncoderLayerWeights,
    normalized: &MlxArray,
    compiled_swiglu: &MlxCompiledSwiGlu,
) -> Result<MlxArray, QwenImage21EngineError> {
    let gated = weights.gate.forward(runtime, normalized)?;
    let up_projected = weights.up.forward(runtime, normalized)?;
    let combined = runtime.apply_compiled_swiglu(compiled_swiglu, &gated, &up_projected)?;
    weights.down.forward(runtime, &combined)
}
