//! Causal scaled dot-product attention over grouped query heads:
//!
//! ```text
//! a[h] = softmax(q[h]ᵀ k[g] / √D) v[g]        g = h / (query heads / key-value heads)
//! ```
//!
//! A program's own tokens read each other causally. Earlier tokens come from
//! the context: a fixed number of key and value slots the program reads from
//! its inputs, with a mask saying which slots hold a token. The slots are
//! never copied inside the program: their scores are a matmul of their own,
//! and so is their share of the attended values, so a reply token costs two
//! matmuls over the context and nothing that grows.
//!
//! The tokens stay on the last axis throughout and the softmax runs over
//! axis 1, the layout the Neural Engine's own operations use.

use super::banked_attention::{BankedAttentionContext, attended_with_banked_context};
use super::layer_error::DecoderLayerError;
use super::layer_shape::AttentionMixerShape;
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::graph_interface::GraphFeature;
use crate::weights::half_precision::f32_slice_to_f16_bits;

/// What a score becomes where a query may not look: an empty context slot, or
/// a token after the query's own. Far below any real score, far inside fp16.
pub const MASKED_SCORE: f32 = -1.0e4;

pub const CONTEXT_KEYS_NAME: &str = "context_keys";
pub const CONTEXT_VALUES_NAME: &str = "context_values";
pub const CONTEXT_MASK_NAME: &str = "context_mask";

const KEY_AXIS: usize = 1;

/// Earlier tokens' keys and values, as the program's inputs hold them.
pub struct AttentionContext {
    /// `[1, key-value channels, 1, context slots]` when `keys_and_values_are_slot_major`
    /// is false, or `[key-value heads, context slots, head_dimension]` when true.
    pub keys: GraphValue,
    /// Same layout as `keys`.
    pub values: GraphValue,
    /// `[1, context slots, 1, 1]`: 0 for a slot holding a token, `MASKED_SCORE` for an empty one.
    pub mask: GraphValue,
    /// When true, `keys` and `values` are already `[groups, slots, head_dim]`
    /// (transposed from slot-major `[1, slots, 1, 2 * kv_channels]` `MLState`).
    pub keys_and_values_are_slot_major: bool,
}

impl AttentionContext {
    /// Declares the context's inputs for a program written with context
    /// slots; a program that starts a prompt has none.
    pub fn inputs(
        graph: &mut MilGraph,
        mixer_shape: AttentionMixerShape,
    ) -> Result<Option<Self>, DecoderLayerError> {
        Self::inputs_named(
            graph,
            mixer_shape,
            CONTEXT_KEYS_NAME,
            CONTEXT_VALUES_NAME,
            CONTEXT_MASK_NAME,
        )
    }

    /// The same inputs under caller-chosen names, so several attention layers
    /// can share one program without colliding.
    pub fn inputs_named(
        graph: &mut MilGraph,
        mixer_shape: AttentionMixerShape,
        keys_name: &str,
        values_name: &str,
        mask_name: &str,
    ) -> Result<Option<Self>, DecoderLayerError> {
        let slot_count = mixer_shape.context_token_count;
        if slot_count == 0 {
            return Ok(None);
        }
        let key_value_channels = mixer_shape.key_value_channels();
        Ok(Some(Self {
            keys: graph.input(GraphFeature::new(
                keys_name,
                key_value_channels,
                slot_count,
            )?),
            values: graph.input(GraphFeature::new(
                values_name,
                key_value_channels,
                slot_count,
            )?),
            mask: graph.input(GraphFeature::new(mask_name, slot_count, 1)?),
            keys_and_values_are_slot_major: false,
        }))
    }
}

/// The program's own tokens, head-major with the tokens last: queries as
/// `[1, query heads, D, tokens]` or `[1, query channels, 1, tokens]`, keys
/// and values likewise over the key-value heads.
#[derive(Clone, Copy)]
pub struct AttentionOperands<'values> {
    pub queries: &'values GraphValue,
    pub keys: &'values GraphValue,
    pub values: &'values GraphValue,
}

/// The attended values, `[1, query channels, 1, tokens]`.
pub fn attended_values(
    graph: &mut MilGraph,
    operands: AttentionOperands<'_>,
    context: Option<&AttentionContext>,
    mixer_shape: AttentionMixerShape,
) -> Result<GraphValue, DecoderLayerError> {
    let group_count = mixer_shape.key_value_head_count;
    if group_count == 0 || !mixer_shape.query_head_count.is_multiple_of(group_count) {
        return Err(DecoderLayerError::UnevenQueryGroups {
            query_head_count: mixer_shape.query_head_count,
            key_value_head_count: group_count,
        });
    }
    let sizes = AttentionSizes {
        group_count,
        queries_per_group: mixer_shape.queries_per_key_value_head(),
        head_dimension: mixer_shape.head_dimension,
        token_count: operands.queries.dimensions()[3],
    };
    let query_columns = query_columns(graph, operands.queries, sizes)?;
    let new_keys = graph.reshape(
        operands.keys,
        &[group_count, sizes.head_dimension, sizes.token_count],
    )?;
    let new_values = graph.reshape(
        operands.values,
        &[group_count, sizes.head_dimension, sizes.token_count],
    )?;
    let new_scores = scores(graph, &new_keys, &query_columns, sizes)?;
    let new_scores = causally_masked(graph, &new_scores, sizes.token_count)?;
    let attended = match context {
        None => {
            let weights = graph.softmax(&new_scores, KEY_AXIS as i32)?;
            weighted_values(graph, &new_values, &weights, sizes)?
        }
        Some(context) => attended_with_context(
            graph,
            context,
            (&new_scores, &new_values),
            &query_columns,
            sizes,
        )?,
    };
    head_major_channels(graph, &attended, sizes)
}

/// The attended values, `[1, query channels, 1, tokens]`, using online banked
/// FlashAttention across active + archive KV banks.
pub fn attended_values_banked(
    graph: &mut MilGraph,
    operands: AttentionOperands<'_>,
    context: &BankedAttentionContext,
    mixer_shape: AttentionMixerShape,
) -> Result<GraphValue, DecoderLayerError> {
    let group_count = mixer_shape.key_value_head_count;
    if group_count == 0 || !mixer_shape.query_head_count.is_multiple_of(group_count) {
        return Err(DecoderLayerError::UnevenQueryGroups {
            query_head_count: mixer_shape.query_head_count,
            key_value_head_count: group_count,
        });
    }
    let sizes = AttentionSizes {
        group_count,
        queries_per_group: mixer_shape.queries_per_key_value_head(),
        head_dimension: mixer_shape.head_dimension,
        token_count: operands.queries.dimensions()[3],
    };
    let query_columns = query_columns(graph, operands.queries, sizes)?;
    let new_keys = graph.reshape(
        operands.keys,
        &[group_count, sizes.head_dimension, sizes.token_count],
    )?;
    let new_values = graph.reshape(
        operands.values,
        &[group_count, sizes.head_dimension, sizes.token_count],
    )?;
    let new_scores = scores(graph, &new_keys, &query_columns, sizes)?;
    let new_scores = causally_masked(graph, &new_scores, sizes.token_count)?;
    let attended = attended_with_banked_context(
        graph,
        context,
        (&new_scores, &new_values),
        &query_columns,
        sizes,
    )?;
    head_major_channels(graph, &attended, sizes)
}

#[derive(Clone, Copy)]
pub(super) struct AttentionSizes {
    /// Key-value heads, each serving `queries_per_group` query heads.
    pub(super) group_count: usize,
    pub(super) queries_per_group: usize,
    pub(super) head_dimension: usize,
    pub(super) token_count: usize,
}

impl AttentionSizes {
    /// One column a query head and token.
    pub(super) fn query_column_count(&self) -> usize {
        self.queries_per_group * self.token_count
    }
}

/// The queries as `[groups, D, queries per group · tokens]` columns.
fn query_columns(
    graph: &mut MilGraph,
    queries: &GraphValue,
    sizes: AttentionSizes,
) -> Result<GraphValue, DecoderLayerError> {
    let grouped = graph.reshape(
        queries,
        &[
            sizes.group_count,
            sizes.queries_per_group,
            sizes.head_dimension,
            sizes.token_count,
        ],
    )?;
    let dimension_major = graph.transpose(&grouped, &[0, 2, 1, 3])?;
    Ok(graph.reshape(
        &dimension_major,
        &[
            sizes.group_count,
            sizes.head_dimension,
            sizes.query_column_count(),
        ],
    )?)
}

/// `kᵀq / √D` as `[groups, keys, queries per group, tokens]`. The scale comes
/// after the matmul, so no product inside it is made smaller than it is.
fn scores(
    graph: &mut MilGraph,
    keys: &GraphValue,
    query_columns: &GraphValue,
    sizes: AttentionSizes,
) -> Result<GraphValue, DecoderLayerError> {
    let key_count = keys.dimensions()[2];
    let dot_products = graph.matmul(keys, query_columns, true, false)?;
    let scaled = graph.scale(&dot_products, 1.0 / (sizes.head_dimension as f32).sqrt())?;
    Ok(graph.reshape(
        &scaled,
        &[
            sizes.group_count,
            key_count,
            sizes.queries_per_group,
            sizes.token_count,
        ],
    )?)
}

/// Adds `MASKED_SCORE` where a key's token comes after the query's.
fn causally_masked(
    graph: &mut MilGraph,
    new_scores: &GraphValue,
    token_count: usize,
) -> Result<GraphValue, DecoderLayerError> {
    if token_count == 1 {
        return Ok(new_scores.clone());
    }
    let mut later_key_scores = vec![0.0_f32; token_count * token_count];
    for key_token in 0..token_count {
        for query_token in 0..key_token {
            later_key_scores[key_token * token_count + query_token] = MASKED_SCORE;
        }
    }
    let causal_mask = graph.fp16_constant(
        &[1, token_count, 1, token_count],
        &f32_slice_to_f16_bits(&later_key_scores),
    )?;
    Ok(graph.binary(BinaryOperation::Add, new_scores, &causal_mask)?)
}

fn context_scores_and_values(
    graph: &mut MilGraph,
    context: &AttentionContext,
    query_columns: &GraphValue,
    sizes: AttentionSizes,
) -> Result<(usize, GraphValue, GraphValue), DecoderLayerError> {
    if context.keys_and_values_are_slot_major {
        let slot_count = context.keys.dimensions()[1];
        let dot_products = graph.matmul(&context.keys, query_columns, false, false)?;
        let scaled = graph.scale(&dot_products, 1.0 / (sizes.head_dimension as f32).sqrt())?;
        let reshaped = graph.reshape(
            &scaled,
            &[
                sizes.group_count,
                slot_count,
                sizes.queries_per_group,
                sizes.token_count,
            ],
        )?;
        Ok((slot_count, context.values.clone(), reshaped))
    } else {
        let slot_count = context.keys.dimensions()[3];
        let grouped_slots = [sizes.group_count, sizes.head_dimension, slot_count];
        let keys = graph.reshape(&context.keys, &grouped_slots)?;
        let values = graph.reshape(&context.values, &grouped_slots)?;
        let scored = scores(graph, &keys, query_columns, sizes)?;
        Ok((slot_count, values, scored))
    }
}

/// One softmax over the context's slots and the program's own tokens, then
/// each side's share of the attended values.
fn attended_with_context(
    graph: &mut MilGraph,
    context: &AttentionContext,
    (new_scores, new_values): (&GraphValue, &GraphValue),
    query_columns: &GraphValue,
    sizes: AttentionSizes,
) -> Result<GraphValue, DecoderLayerError> {
    let (slot_count, context_values, context_scores) =
        context_scores_and_values(graph, context, query_columns, sizes)?;
    let context_scores = graph.binary(BinaryOperation::Add, &context_scores, &context.mask)?;
    let all_scores = graph.concat(&[&context_scores, new_scores], KEY_AXIS)?;
    let weights = graph.softmax(&all_scores, KEY_AXIS as i32)?;
    let context_weights = graph.slice_axis(&weights, KEY_AXIS, 0, slot_count)?;
    let new_weights = graph.slice_axis(&weights, KEY_AXIS, slot_count, sizes.token_count)?;
    let from_context = if context.keys_and_values_are_slot_major {
        weighted_values_slot_major(graph, &context_values, &context_weights, sizes)?
    } else {
        weighted_values(graph, &context_values, &context_weights, sizes)?
    };
    let from_new_tokens = weighted_values(graph, new_values, &new_weights, sizes)?;
    Ok(graph.binary(BinaryOperation::Add, &from_context, &from_new_tokens)?)
}

/// `vᵀ w` as `[groups, D, queries per group · tokens]`, from slot-major
/// `[groups, slots, D]` values and `[groups, slots, queries per group, tokens]` weights.
fn weighted_values_slot_major(
    graph: &mut MilGraph,
    values: &GraphValue,
    weights: &GraphValue,
    sizes: AttentionSizes,
) -> Result<GraphValue, DecoderLayerError> {
    let key_count = values.dimensions()[1];
    let weight_columns = graph.reshape(
        weights,
        &[sizes.group_count, key_count, sizes.query_column_count()],
    )?;
    Ok(graph.matmul(values, &weight_columns, true, false)?)
}

/// `v w` as `[groups, D, queries per group · tokens]`, from `[groups, D, keys]`
/// values and `[groups, keys, queries per group, tokens]` weights.
pub(super) fn weighted_values(
    graph: &mut MilGraph,
    values: &GraphValue,
    weights: &GraphValue,
    sizes: AttentionSizes,
) -> Result<GraphValue, DecoderLayerError> {
    let key_count = values.dimensions()[2];
    let weight_columns = graph.reshape(
        weights,
        &[sizes.group_count, key_count, sizes.query_column_count()],
    )?;
    Ok(graph.matmul(values, &weight_columns, false, false)?)
}

/// `[groups, D, queries per group · tokens]` back to `[1, query channels, 1,
/// tokens]`, a head's dimensions side by side.
fn head_major_channels(
    graph: &mut MilGraph,
    attended: &GraphValue,
    sizes: AttentionSizes,
) -> Result<GraphValue, DecoderLayerError> {
    let dimension_major = graph.reshape(
        attended,
        &[
            sizes.group_count,
            sizes.head_dimension,
            sizes.queries_per_group,
            sizes.token_count,
        ],
    )?;
    let head_major = graph.transpose(&dimension_major, &[0, 2, 1, 3])?;
    let query_channels = sizes.group_count * sizes.queries_per_group * sizes.head_dimension;
    Ok(graph.reshape(&head_major, &[1, query_channels, 1, sizes.token_count])?)
}

#[cfg(test)]
#[path = "causal_attention_tests.rs"]
mod tests;
