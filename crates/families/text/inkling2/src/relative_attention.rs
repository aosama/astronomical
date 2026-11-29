//! Attention with a learned bias over how far back a key is, and a sink
//! every query may attend to in place of any key.
//!
//! This is the reference's unfused path. Positions are absolute, so the
//! same code serves a whole sequence, a later prompt chunk and one reply
//! token read from a rotated window.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::array_helpers::{float32, float32_scalar};
use crate::visit_state::AttentionView;

pub(crate) struct AttentionQueries<'rows> {
    /// `[1, query_heads, queries, head_dimension]`.
    pub(crate) queries: &'rows MlxArray,
    /// `[1, queries, query_heads, relative_extent]`: each query's bias for
    /// every distance it can name.
    pub(crate) distance_bias: &'rows MlxArray,
    /// `[1, queries, query_heads]`.
    pub(crate) sink_logits: &'rows MlxArray,
    pub(crate) score_scale: f32,
    /// Zero when every earlier key is visible.
    pub(crate) sliding_window_tokens: i32,
}

/// Several query heads share each key-value head, so every array is
/// arranged `[1, key_heads, queries_per_key_head, queries, ...]`.
struct GroupedShape {
    key_heads: i32,
    queries_per_key_head: i32,
    query_count: i32,
    key_count: i32,
    head_dimension: i32,
}

impl GroupedShape {
    fn of(attention_queries: &AttentionQueries<'_>, attention_view: &AttentionView) -> Self {
        let query_shape = attention_queries.queries.shape();
        let key_heads = attention_view.keys.shape()[1];
        Self {
            key_heads,
            queries_per_key_head: query_shape[1] / key_heads,
            query_count: query_shape[2],
            key_count: attention_view.keys.shape()[2],
            head_dimension: query_shape[3],
        }
    }

    fn with_last_axis(&self, last_axis: i32) -> [i32; 5] {
        [
            1,
            self.key_heads,
            self.queries_per_key_head,
            self.query_count,
            last_axis,
        ]
    }
}

/// Returns `[1, queries, query_heads, head_dimension]`.
pub(crate) fn relative_attention(
    runtime: &MlxRuntime,
    attention_queries: &AttentionQueries<'_>,
    attention_view: &AttentionView,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = GroupedShape::of(attention_queries, attention_view);
    let key_logits = key_logits(runtime, attention_queries, attention_view, &shape)?;
    let sink_logits = runtime.transpose_axes(
        &float32(runtime, attention_queries.sink_logits)?,
        &[0, 2, 1],
    )?;
    let sink_logits = runtime.reshape(&sink_logits, &shape.with_last_axis(1))?;
    // The sink takes part in the softmax and is then dropped, so a query can
    // spend weight on attending to nothing.
    let weights_with_sink = runtime.softmax_axis(
        &runtime.concatenate_axis(&[&key_logits, &sink_logits], -1)?,
        -1,
    )?;
    let key_weights = runtime.slice(
        &weights_with_sink,
        &[0, 0, 0, 0, 0],
        &shape.with_last_axis(shape.key_count),
        &[1, 1, 1, 1, 1],
    )?;
    attended_values(runtime, &key_weights, attention_view, &shape)
}

/// Query-key products plus the distance bias, with hidden keys at negative
/// infinity; `[1, key_heads, queries_per_key_head, queries, keys]`.
fn key_logits(
    runtime: &MlxRuntime,
    attention_queries: &AttentionQueries<'_>,
    attention_view: &AttentionView,
    shape: &GroupedShape,
) -> Result<MlxArray, MlxRuntimeError> {
    let bias_and_mask = runtime.reshape(
        &distance_bias_and_mask(runtime, attention_queries, attention_view)?,
        &shape.with_last_axis(shape.key_count),
    )?;
    let grouped_queries = runtime.reshape(
        &float32(runtime, attention_queries.queries)?,
        &shape.with_last_axis(shape.head_dimension),
    )?;
    let keys_per_group = runtime.expand_dims(&float32(runtime, &attention_view.keys)?, 2)?;
    let keys_transposed = runtime.swapaxes(&keys_per_group, -1, -2)?;
    let score_scale = float32_scalar(runtime, attention_queries.score_scale)?;
    let scaled_products = runtime.multiply(
        &runtime.matmul(&grouped_queries, &keys_transposed)?,
        &score_scale,
    )?;
    Ok(runtime.add(&scaled_products, &bias_and_mask)?)
}

/// Mixes the values by the key weights and regroups the heads.
fn attended_values(
    runtime: &MlxRuntime,
    key_weights: &MlxArray,
    attention_view: &AttentionView,
    shape: &GroupedShape,
) -> Result<MlxArray, MlxRuntimeError> {
    let values_per_group = runtime.expand_dims(&attention_view.values, 2)?;
    let attended = runtime.matmul(
        &runtime.astype(key_weights, attention_view.values.dtype())?,
        &values_per_group,
    )?;
    let query_heads = shape.key_heads * shape.queries_per_key_head;
    let attended = runtime.reshape(
        &attended,
        &[1, query_heads, shape.query_count, shape.head_dimension],
    )?;
    Ok(runtime.transpose_axes(&attended, &[0, 2, 1, 3])?)
}

/// `[1, query_heads, queries, keys]`: the distance bias where a key is
/// visible and negative infinity where it is not.
fn distance_bias_and_mask(
    runtime: &MlxRuntime,
    attention_queries: &AttentionQueries<'_>,
    attention_view: &AttentionView,
) -> Result<MlxArray, MlxRuntimeError> {
    let distances = runtime.subtract(
        &runtime.expand_dims(&attention_view.query_positions, 1)?,
        &runtime.expand_dims(&attention_view.key_positions, 0)?,
    )?;
    let distance_bias = distance_bias(runtime, attention_queries.distance_bias, &distances)?;
    let visible = visible_keys(runtime, &distances, attention_queries.sliding_window_tokens)?;
    let hidden = float32_scalar(runtime, f32::NEG_INFINITY)?;
    Ok(runtime.where_select(&visible, &distance_bias, &hidden)?)
}

/// Looks up each query's bias for its distance to each key;
/// `[1, query_heads, queries, keys]`.
fn distance_bias(
    runtime: &MlxRuntime,
    bias_by_distance: &MlxArray,
    distances: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let bias_shape = bias_by_distance.shape();
    let (query_count, query_heads, relative_extent) = (bias_shape[1], bias_shape[2], bias_shape[3]);
    let key_count = distances.shape()[1];
    let bias_per_head = runtime.transpose_axes(bias_by_distance, &[0, 2, 1, 3])?;
    let named_distance = runtime.astype(
        &runtime.clip(distances, 0.0, (relative_extent - 1) as f32)?,
        MlxDtype::Int32,
    )?;
    let named_distance = runtime.broadcast_to(
        &runtime.reshape(&named_distance, &[1, 1, query_count, key_count])?,
        &[1, query_heads, query_count, key_count],
    )?;
    let named_bias = float32(
        runtime,
        &runtime.take_along_axis(&bias_per_head, &named_distance, -1)?,
    )?;
    // Past the extent the model learned no bias, which is a bias of zero,
    // not a hidden key: full attention still sees those keys.
    let within_extent =
        runtime.less(distances, &float32_scalar(runtime, relative_extent as f32)?)?;
    Ok(runtime.where_select(&within_extent, &named_bias, &float32_scalar(runtime, 0.0)?)?)
}

/// A key is visible when it is not in the query's future and, for a sliding
/// layer, when it is inside the window.
fn visible_keys(
    runtime: &MlxRuntime,
    distances: &MlxArray,
    sliding_window_tokens: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let not_in_future = runtime.greater_equal(distances, &float32_scalar(runtime, 0.0)?)?;
    if sliding_window_tokens == 0 {
        return Ok(not_in_future);
    }
    let window = float32_scalar(runtime, sliding_window_tokens as f32)?;
    let inside_window = runtime.less(distances, &window)?;
    Ok(runtime.logical_and(&not_in_future, &inside_window)?)
}
