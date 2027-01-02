//! Attention with a learned bias over how far back a key is, and a sink
//! every query may attend to in place of any key.
//!
//! Positions are absolute, so the same code serves a whole sequence, a
//! later prompt chunk and one reply token read from a rotated window.
//!
//! Each query's attention is independent of every other query's, so the
//! queries of a chunk are scored in blocks. The score arrays hold one entry
//! per query head, per query and per stored key; scoring a whole chunk at
//! once against a long context would hold gigabytes of them, and scoring
//! it in blocks gives the same rows from a bounded amount.
//!
//! Blocks are evaluated one at a time. Built as one graph, MLX may run them
//! side by side and hold every block's score arrays together, which on the
//! first published pack kept half of the memory the blocks were meant to
//! save (measured: 7.6 GB for a chunk at a 32,768-token context, against
//! 16 GB unblocked).

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::network::precision::{narrowed, wide_scalar, widened};
use crate::request_memory::AttentionView;

pub(super) struct AttentionQueries<'rows> {
    /// `[1, query_heads, queries, head_dimension]`.
    pub(super) queries: &'rows MlxArray,
    /// `[1, queries, query_heads, relative_extent]`: each query's bias for
    /// every distance it can name.
    pub(super) distance_bias: &'rows MlxArray,
    /// `[1, queries, query_heads]`.
    pub(super) sink_logits: &'rows MlxArray,
    /// `[queries]`: each query's absolute position, wide.
    pub(super) query_positions: &'rows MlxArray,
    pub(super) score_scale: f32,
    /// The most bytes one score array may take; the queries are scored in
    /// blocks no larger than this allows.
    pub(super) score_block_bytes: u64,
    /// How many of the most recent keys a query may see; `None` for all.
    pub(super) visible_window_tokens: Option<i32>,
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

/// Bytes of one entry of a score array, which is wide.
const SCORE_ELEMENT_BYTES: u64 = 4;
/// MLX's GPU matrix product takes a different path for one row than for
/// several, so a block is never cut down to one row of a longer chunk.
const SMALLEST_BLOCK_QUERIES: i32 = 2;

/// How many queries one block may hold so a score array stays within
/// `score_block_bytes`.
pub(super) fn queries_per_block(query_heads: i32, key_count: i32, score_block_bytes: u64) -> i32 {
    let bytes_per_query = (query_heads.max(1) as u64)
        .saturating_mul(key_count.max(1) as u64)
        .saturating_mul(SCORE_ELEMENT_BYTES);
    let affordable_queries = score_block_bytes / bytes_per_query;
    i32::try_from(affordable_queries)
        .unwrap_or(i32::MAX)
        .max(SMALLEST_BLOCK_QUERIES)
}

/// Returns `[1, queries, query_heads, head_dimension]`.
pub(super) fn attend(
    runtime: &MlxRuntime,
    attention_queries: &AttentionQueries<'_>,
    attention_view: &AttentionView,
) -> Result<MlxArray, MlxRuntimeError> {
    if let Some(fused) = super::relative_sink_sdpa_kernels::try_attend_relative_sink_sdpa(
        runtime,
        attention_queries,
        attention_view,
    )? {
        return Ok(fused);
    }
    attend_composed(runtime, attention_queries, attention_view)
}

/// Composed MLX fallback for non-macOS hosts and arbitrary synthetic test shapes.
pub(super) fn attend_composed(
    runtime: &MlxRuntime,
    attention_queries: &AttentionQueries<'_>,
    attention_view: &AttentionView,
) -> Result<MlxArray, MlxRuntimeError> {
    let query_shape = attention_queries.queries.shape();
    let (query_heads, query_count) = (query_shape[1], query_shape[2]);
    let block_queries = queries_per_block(
        query_heads,
        attention_view.keys.shape()[2],
        attention_queries.score_block_bytes,
    );
    let stored_keys = StoredKeys::of(runtime, attention_view)?;
    if query_count <= block_queries {
        return attend_block(runtime, attention_queries, &stored_keys);
    }
    let mut attended_blocks = Vec::new();
    let mut first_query = 0;
    while first_query < query_count {
        // A last block of one query would take the single-row path, so it
        // joins the block before it.
        let mut end_query = (first_query + block_queries).min(query_count);
        if query_count - end_query < SMALLEST_BLOCK_QUERIES {
            end_query = query_count;
        }
        let block = QueryBlock::cut(runtime, attention_queries, first_query, end_query)?;
        let attended_block =
            attend_block(runtime, &block.queries(attention_queries), &stored_keys)?;
        runtime.evaluate_arrays(&[&attended_block])?;
        attended_blocks.push(attended_block);
        first_query = end_query;
    }
    let attended_blocks_borrowed: Vec<&MlxArray> = attended_blocks.iter().collect();
    Ok(runtime.concatenate_axis(&attended_blocks_borrowed, 1)?)
}

/// The stored keys and values as every block reads them, prepared once.
struct StoredKeys<'view> {
    view: &'view AttentionView,
    /// `[1, key_heads, 1, head_dimension, keys]`, wide.
    keys_transposed: MlxArray,
    /// `[1, key_heads, 1, keys, head_dimension]`, compact.
    values_per_group: MlxArray,
}

impl<'view> StoredKeys<'view> {
    fn of(runtime: &MlxRuntime, view: &'view AttentionView) -> Result<Self, MlxRuntimeError> {
        let keys_per_group = runtime.expand_dims(&widened(runtime, &view.keys)?, 2)?;
        Ok(Self {
            view,
            keys_transposed: runtime.swapaxes(&keys_per_group, -1, -2)?,
            values_per_group: runtime.expand_dims(&view.values, 2)?,
        })
    }
}

/// The queries `first_query..end_query` of a chunk.
struct QueryBlock {
    queries: MlxArray,
    distance_bias: MlxArray,
    sink_logits: MlxArray,
    query_positions: MlxArray,
}

impl QueryBlock {
    fn cut(
        runtime: &MlxRuntime,
        chunk: &AttentionQueries<'_>,
        first_query: i32,
        end_query: i32,
    ) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            queries: slice_along(runtime, chunk.queries, 2, first_query, end_query)?,
            distance_bias: slice_along(runtime, chunk.distance_bias, 1, first_query, end_query)?,
            sink_logits: slice_along(runtime, chunk.sink_logits, 1, first_query, end_query)?,
            query_positions: slice_along(
                runtime,
                chunk.query_positions,
                0,
                first_query,
                end_query,
            )?,
        })
    }

    fn queries<'block>(&'block self, chunk: &AttentionQueries<'_>) -> AttentionQueries<'block> {
        AttentionQueries {
            queries: &self.queries,
            distance_bias: &self.distance_bias,
            sink_logits: &self.sink_logits,
            query_positions: &self.query_positions,
            score_scale: chunk.score_scale,
            score_block_bytes: chunk.score_block_bytes,
            visible_window_tokens: chunk.visible_window_tokens,
        }
    }
}

/// The entries `first_entry..end_entry` of `rows` along `axis`.
fn slice_along(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    axis: usize,
    first_entry: i32,
    end_entry: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = rows.shape();
    let mut starts = vec![0; shape.len()];
    let mut stops = shape.clone();
    starts[axis] = first_entry;
    stops[axis] = end_entry;
    Ok(runtime.slice(rows, &starts, &stops, &vec![1; shape.len()])?)
}

/// Scores one block of queries against every stored key.
fn attend_block(
    runtime: &MlxRuntime,
    attention_queries: &AttentionQueries<'_>,
    stored_keys: &StoredKeys<'_>,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = GroupedShape::of(attention_queries, stored_keys.view);
    let key_logits = key_logits(runtime, attention_queries, stored_keys, &shape)?;
    let sink_logits = runtime.transpose_axes(
        &widened(runtime, attention_queries.sink_logits)?,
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
    attended_values(runtime, &key_weights, stored_keys, &shape)
}

/// Query-key products plus the distance bias, with hidden keys at negative
/// infinity; `[1, key_heads, queries_per_key_head, queries, keys]`.
fn key_logits(
    runtime: &MlxRuntime,
    attention_queries: &AttentionQueries<'_>,
    stored_keys: &StoredKeys<'_>,
    shape: &GroupedShape,
) -> Result<MlxArray, MlxRuntimeError> {
    let bias_and_mask = runtime.reshape(
        &distance_bias_and_mask(runtime, attention_queries, stored_keys.view)?,
        &shape.with_last_axis(shape.key_count),
    )?;
    let grouped_queries = runtime.reshape(
        &widened(runtime, attention_queries.queries)?,
        &shape.with_last_axis(shape.head_dimension),
    )?;
    let score_scale = wide_scalar(runtime, attention_queries.score_scale)?;
    let scaled_products = runtime.multiply(
        &runtime.matmul(&grouped_queries, &stored_keys.keys_transposed)?,
        &score_scale,
    )?;
    Ok(runtime.add(&scaled_products, &bias_and_mask)?)
}

/// Mixes the values by the key weights and regroups the heads.
fn attended_values(
    runtime: &MlxRuntime,
    key_weights: &MlxArray,
    stored_keys: &StoredKeys<'_>,
    shape: &GroupedShape,
) -> Result<MlxArray, MlxRuntimeError> {
    let attended = runtime.matmul(
        &narrowed(runtime, key_weights, stored_keys.values_per_group.dtype())?,
        &stored_keys.values_per_group,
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
        &runtime.expand_dims(attention_queries.query_positions, 1)?,
        &runtime.expand_dims(&attention_view.key_positions, 0)?,
    )?;
    let distance_bias = distance_bias(runtime, attention_queries.distance_bias, &distances)?;
    let visible = visible_keys(runtime, &distances, attention_queries.visible_window_tokens)?;
    let hidden = wide_scalar(runtime, f32::NEG_INFINITY)?;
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
    let named_bias = widened(
        runtime,
        &runtime.take_along_axis(&bias_per_head, &named_distance, -1)?,
    )?;
    // Past the extent the model learned no bias, which is a bias of zero,
    // not a hidden key: whole-context attention still sees those keys.
    let within_extent = runtime.less(distances, &wide_scalar(runtime, relative_extent as f32)?)?;
    Ok(runtime.where_select(&within_extent, &named_bias, &wide_scalar(runtime, 0.0)?)?)
}

/// A key is visible when it is not in the query's future and, for a sliding
/// layer, when it is inside the window.
fn visible_keys(
    runtime: &MlxRuntime,
    distances: &MlxArray,
    visible_window_tokens: Option<i32>,
) -> Result<MlxArray, MlxRuntimeError> {
    let not_in_future = runtime.greater_equal(distances, &wide_scalar(runtime, 0.0)?)?;
    let Some(window_tokens) = visible_window_tokens else {
        return Ok(not_in_future);
    };
    let window = wide_scalar(runtime, window_tokens as f32)?;
    let inside_window = runtime.less(distances, &window)?;
    Ok(runtime.logical_and(&not_in_future, &inside_window)?)
}

#[cfg(test)]
#[path = "relative_scoring_tests.rs"]
mod relative_scoring_tests;
