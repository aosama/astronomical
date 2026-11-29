//! One visit's self-attention: project, convolve keys and values over the
//! last few tokens, clip, attend with the distance bias, gate, project out.
//!
//! Number types follow the reference exactly: activations are bfloat16 and
//! each clip, norm, scaling and gate runs in float32 and rounds back. Any
//! other choice moves every later visit away from the pinned fixtures.

use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::array_helpers::{float32, float32_scalar};
use crate::layer_weights::{AffineProjection, AttentionWeights, KeyValueConvolution};
use crate::relative_attention::{AttentionQueries, relative_attention};
use crate::short_convolution::{dynamic_short_convolution, static_short_convolution};
use crate::text_configuration::InklingTextConfiguration;
use crate::visit_state::{ConvolutionWindow, VisitState};

/// Keeps the clip's division finite for a zero vector.
const CLIP_LENGTH_EPSILON: f32 = 1e-6;

/// The normed inputs of attention, each `[1, tokens, hidden]`. A sliding
/// layer feeds one stream to all three.
pub(crate) struct AttentionStreams {
    pub(crate) query: MlxArray,
    pub(crate) key: MlxArray,
    pub(crate) value: MlxArray,
}

/// Returns the attention output, `[1, tokens, hidden]`, and stores this
/// chunk's keys, values and convolution rows in the visit's state.
pub(crate) fn self_attention(
    runtime: &MlxRuntime,
    attention: &AttentionWeights,
    streams: &AttentionStreams,
    visit_state: &mut VisitState<'_>,
    configuration: &InklingTextConfiguration,
    performance_attribution: &mut PerformanceAttribution,
) -> Result<MlxArray, MlxRuntimeError> {
    let first_position = visit_state.next_position();
    let keys = convolved_projection(
        runtime,
        &attention.key_projection,
        &attention.key_convolution,
        &streams.key,
        visit_state.convolution_window(ConvolutionWindow::Key),
        configuration,
    )?;
    let values = convolved_projection(
        runtime,
        &attention.value_projection,
        &attention.value_convolution,
        &streams.value,
        visit_state.convolution_window(ConvolutionWindow::Value),
        configuration,
    )?;
    let key_heads = key_heads(runtime, &keys, configuration)?;
    let value_heads = value_heads(runtime, &values, configuration)?;
    let query_heads = QueryHeads::build(
        runtime,
        attention,
        &streams.query,
        first_position,
        configuration,
    )?;
    let attention_view = visit_state.append_keys_and_values(
        runtime,
        &key_heads,
        &value_heads,
        performance_attribution,
    )?;
    let sink_logits = attention.sink_projection.project(runtime, &streams.query)?;
    let attended = relative_attention(
        runtime,
        &AttentionQueries {
            queries: &query_heads.queries,
            distance_bias: &query_heads.distance_bias,
            sink_logits: &sink_logits,
            score_scale: (configuration.head_dimension as f32).powf(-0.5),
            sliding_window_tokens: attention.sliding_window_tokens,
        },
        &attention_view,
    )?;
    gated_output(runtime, attention, &streams.query, &attended)
}

/// Projects a stream to keys or values and runs the layer's short
/// convolution over them; `[1, tokens, key_value_heads * head_dimension]`.
fn convolved_projection(
    runtime: &MlxRuntime,
    projection: &AffineProjection,
    convolution: &KeyValueConvolution,
    stream: &MlxArray,
    preceding_rows: &mut engine_core::ConvolutionState,
    configuration: &InklingTextConfiguration,
) -> Result<MlxArray, MlxRuntimeError> {
    let projected = projection.project(runtime, stream)?;
    match convolution {
        KeyValueConvolution::Static { kernel } => {
            static_short_convolution(runtime, &projected, kernel, preceding_rows)
        }
        KeyValueConvolution::Dynamic {
            static_kernel,
            tap_projection,
        } => dynamic_short_convolution(
            runtime,
            &projected,
            stream,
            static_kernel,
            tap_projection,
            configuration.key_value_head_count,
            preceding_rows,
        ),
    }
}

/// Clipped keys as `[1, key_value_heads, tokens, head_dimension]`.
fn key_heads(
    runtime: &MlxRuntime,
    keys: &MlxArray,
    configuration: &InklingTextConfiguration,
) -> Result<MlxArray, MlxRuntimeError> {
    let per_head = split_heads(runtime, keys, configuration.key_value_head_count)?;
    let unit_scale = float32_scalar(runtime, 1.0)?;
    let clipped = l2_clip(
        runtime,
        &per_head,
        &unit_scale,
        configuration.query_key_clip_threshold,
    )?;
    Ok(runtime.transpose_axes(&clipped, &[0, 2, 1, 3])?)
}

/// Unit-RMS values as `[1, key_value_heads, tokens, head_dimension]`.
fn value_heads(
    runtime: &MlxRuntime,
    values: &MlxArray,
    configuration: &InklingTextConfiguration,
) -> Result<MlxArray, MlxRuntimeError> {
    let per_head = split_heads(runtime, values, configuration.key_value_head_count)?;
    let normed = runtime.rms_norm_without_weight(
        &float32(runtime, &per_head)?,
        configuration.rms_norm_epsilon,
    )?;
    let normed = runtime.astype(&normed, values.dtype())?;
    Ok(runtime.transpose_axes(&normed, &[0, 2, 1, 3])?)
}

struct QueryHeads {
    /// `[1, query_heads, tokens, head_dimension]`.
    queries: MlxArray,
    /// `[1, tokens, query_heads, relative_extent]`.
    distance_bias: MlxArray,
}

impl QueryHeads {
    fn build(
        runtime: &MlxRuntime,
        attention: &AttentionWeights,
        query_stream: &MlxArray,
        first_position: i32,
        configuration: &InklingTextConfiguration,
    ) -> Result<Self, MlxRuntimeError> {
        let head_count = configuration.query_head_count;
        let queries = attention.query_projection.project(runtime, query_stream)?;
        let relative_states = attention
            .relative_projection
            .project(runtime, query_stream)?;
        let mut queries = l2_clip(
            runtime,
            &split_heads(runtime, &queries, head_count)?,
            &attention.query_clip_scale,
            configuration.query_key_clip_threshold,
        )?;
        let mut relative_states = l2_clip(
            runtime,
            &split_heads(runtime, &relative_states, head_count)?,
            &attention.relative_clip_scale,
            configuration.relative_clip_threshold,
        )?;
        if attention.sliding_window_tokens == 0 {
            let token_count = query_stream.shape()[1];
            let position_scale =
                log_position_scale(runtime, first_position, token_count, configuration)?;
            queries = scaled_in_float32(runtime, &queries, &position_scale)?;
            relative_states = scaled_in_float32(runtime, &relative_states, &position_scale)?;
        }
        let relative_logits =
            runtime.astype(&attention.relative_logits, relative_states.dtype())?;
        Ok(Self {
            distance_bias: runtime.matmul(&relative_states, &relative_logits)?,
            queries: runtime.transpose_axes(&queries, &[0, 2, 1, 3])?,
        })
    }
}

/// `[1, tokens, 1, 1]`: how much a full-attention query grows with its
/// absolute position. It is 1 up to the floor and grows with the log of
/// the position after it, which keeps attention sharp over long contexts.
pub(crate) fn log_position_scale(
    runtime: &MlxRuntime,
    first_position: i32,
    token_count: i32,
    configuration: &InklingTextConfiguration,
) -> Result<MlxArray, MlxRuntimeError> {
    let positions = runtime.arange_f32(
        f64::from(first_position),
        f64::from(first_position + token_count),
        1.0,
    )?;
    let one = float32_scalar(runtime, 1.0)?;
    let floor = float32_scalar(runtime, configuration.log_scaling_floor_tokens)?;
    let alpha = float32_scalar(runtime, configuration.log_scaling_alpha)?;
    let floors_passed = runtime.maximum(
        &runtime.divide(&runtime.add(&positions, &one)?, &floor)?,
        &one,
    )?;
    let position_scale = runtime.add(
        &one,
        &runtime.multiply(&alpha, &runtime.log(&floors_passed)?)?,
    )?;
    Ok(runtime.reshape(&position_scale, &[1, token_count, 1, 1])?)
}

fn scaled_in_float32(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    scale: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let scaled = runtime.multiply(&float32(runtime, rows)?, scale)?;
    Ok(runtime.astype(&scaled, rows.dtype())?)
}

/// `[1, tokens, width]` as `[1, tokens, head_count, width / head_count]`.
fn split_heads(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    head_count: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let token_count = rows.shape()[1];
    Ok(runtime.reshape(rows, &[1, token_count, head_count, -1])?)
}

/// Scales each head's vector, then shrinks any whose length passes the
/// threshold back onto it.
fn l2_clip(
    runtime: &MlxRuntime,
    head_vectors: &MlxArray,
    scale: &MlxArray,
    threshold: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    let scaled = runtime.multiply(&float32(runtime, head_vectors)?, scale)?;
    let length =
        runtime.sqrt(&runtime.sum_axis(&runtime.multiply(&scaled, &scaled)?, -1, true)?)?;
    let shrink = runtime.minimum(
        &runtime.divide(
            &float32_scalar(runtime, threshold)?,
            &runtime.add(&length, &float32_scalar(runtime, CLIP_LENGTH_EPSILON)?)?,
        )?,
        &float32_scalar(runtime, 1.0)?,
    )?;
    Ok(runtime.astype(&runtime.multiply(&scaled, &shrink)?, head_vectors.dtype())?)
}

/// Gates each attended channel by the query stream, then projects out.
fn gated_output(
    runtime: &MlxRuntime,
    attention: &AttentionWeights,
    query_stream: &MlxArray,
    attended: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let token_count = attended.shape()[1];
    let gate_logits = attention.gate_projection.project(runtime, query_stream)?;
    let attended = runtime.reshape(attended, &[1, token_count, -1])?;
    let gated = runtime.multiply(
        &runtime.astype(&attended, MlxDtype::Float32)?,
        &runtime.sigmoid(&float32(runtime, &gate_logits)?)?,
    )?;
    attention
        .output_projection
        .project(runtime, &runtime.astype(&gated, gate_logits.dtype())?)
}
