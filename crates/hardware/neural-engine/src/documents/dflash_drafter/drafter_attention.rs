//! Pure-ANE GQA cross+self attention and slot-major `MLState` KV updates for
//! DFlash2 drafter layers.
//!
//! Matches `engine_core::speculative_decoding::dflash_drafter::drafter_attention`:
//! - Context K/V rows come from fused target taps, are rotated at their own
//!   positions, and are written into `drafter_kv_<L>` via in-place `slice_update`.
//! - Block Q/K/V rows come from the layer's convolved hidden states, with block
//!   Q/K rotated at the positions immediately after the valid context rows.
//! - Block queries attend over `[updated_context_kv | block_kv]` using the
//!   zero-copy split-matmul GQA pattern from `causal_attention.rs` (avoiding
//!   any full-buffer KV concatenation copy).

use super::drafter_layer::DRAFTER_RESIDUAL_STREAM_SCALE;
use super::drafter_shape::{
    DFlashDrafterError, DFlashDrafterShape, DrafterLayerAttentionKind, DrafterWeightEncoding,
};
use super::drafter_weights::{DrafterLayerWeights, drafter_linear_conv1x1};
use crate::documents::decoder_layer::causal_attention::MASKED_SCORE;
use crate::documents::decoder_layer::root_mean_square_norm::weighted_root_mean_square_norm;
use crate::documents::decoder_layer::rotary_position::rotary_applied;
use crate::documents::decoder_layer::stateful_decoder::unpack_slot_major_kv;
use crate::documents::mil_graph::{GraphStateHandle, GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::weights::half_precision::f32_slice_to_f16_bits;

const CHANNEL_AXIS: usize = 1;
const KEY_AXIS: usize = 1;
const HEAD_DIM_AXIS: usize = 2;

/// Shared per-round inputs fed into every drafter layer's attention sublayer.
pub(super) struct DrafterRoundAttentionInputs {
    pub fused_context_rows: GraphValue,
    pub context_rotary_cosines: GraphValue,
    pub context_rotary_sines: GraphValue,
    pub block_rotary_cosines: GraphValue,
    pub block_rotary_sines: GraphValue,
    pub context_slot_start: GraphValue,
    pub sliding_context_mask: Option<GraphValue>,
    pub full_context_mask: Option<GraphValue>,
}

/// Projects `fused_context_rows` (`[1, H, 1, S]`) into slot-major packed KV
/// rows `[1, S, 1, 2 * kv_channels]` (keys rotated by `context_rotary_*`).
pub(super) fn project_slot_major_context_kv(
    graph: &mut MilGraph,
    fused_context_rows: &GraphValue,
    context_rotary_cosines: &GraphValue,
    context_rotary_sines: &GraphValue,
    layer: &DrafterLayerWeights,
    shape: &DFlashDrafterShape,
    encoding: DrafterWeightEncoding,
) -> Result<GraphValue, DFlashDrafterError> {
    let context_token_count = fused_context_rows.dimensions()[3];
    let context_keys = project_normalized_rotated_heads(
        graph,
        fused_context_rows,
        &layer.key_projection,
        &layer.key_head_norm_gain,
        context_rotary_cosines,
        context_rotary_sines,
        shape.key_value_head_count,
        shape,
        encoding,
    )?;
    let context_values =
        drafter_linear_conv1x1(graph, fused_context_rows, &layer.value_projection, encoding)?;
    let new_kv = graph.concat(&[&context_keys, &context_values], CHANNEL_AXIS)?;
    if context_token_count == 1 {
        Ok(graph.reshape(&new_kv, &[1, 1, 1, shape.key_value_channels() * 2])?)
    } else {
        Ok(graph.transpose(&new_kv, &[0, 3, 2, 1])?)
    }
}

/// Projects `fused_context_rows` (`[1, H, 1, S]`) into rotated K and V heads
/// and writes them into `kv_state` at `slot_start`, returning the refreshed
/// slot-major `[1, kv_slots, 1, 2 * kv_channels]` tensor and state anchor.
#[allow(clippy::too_many_arguments)]
pub(super) fn append_drafter_context_kv(
    graph: &mut MilGraph,
    kv_state: &GraphStateHandle,
    fused_context_rows: &GraphValue,
    context_rotary_cosines: &GraphValue,
    context_rotary_sines: &GraphValue,
    context_slot_start: &GraphValue,
    layer: &DrafterLayerWeights,
    shape: &DFlashDrafterShape,
    encoding: DrafterWeightEncoding,
) -> Result<(GraphValue, GraphValue), DFlashDrafterError> {
    let new_kv_rows = project_slot_major_context_kv(
        graph,
        fused_context_rows,
        context_rotary_cosines,
        context_rotary_sines,
        layer,
        shape,
        encoding,
    )?;
    let existing_kv = graph.read_state(kv_state);
    let updated_kv =
        graph.slice_update_axis(&existing_kv, &new_kv_rows, CHANNEL_AXIS, context_slot_start)?;
    graph.write_state(kv_state, &updated_kv)?;
    let refreshed = graph.read_state(kv_state);
    let state_anchor = graph.slice(&refreshed, &[0, 0, 0, 0], &[1, 1, 1, 1])?;
    Ok((refreshed, state_anchor))
}

/// Runs one drafter layer's full context-update + block attention + output
/// projection, returning `(attended_output, state_anchor)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn drafter_layer_attention(
    graph: &mut MilGraph,
    kv_state: &GraphStateHandle,
    block_rows: &GraphValue,
    inputs: &DrafterRoundAttentionInputs,
    layer: &DrafterLayerWeights,
    layer_kind: DrafterLayerAttentionKind,
    shape: &DFlashDrafterShape,
    encoding: DrafterWeightEncoding,
) -> Result<(GraphValue, GraphValue), DFlashDrafterError> {
    let (updated_kv, state_anchor) = append_drafter_context_kv(
        graph,
        kv_state,
        &inputs.fused_context_rows,
        &inputs.context_rotary_cosines,
        &inputs.context_rotary_sines,
        &inputs.context_slot_start,
        layer,
        shape,
        encoding,
    )?;

    let block_queries = project_normalized_rotated_heads(
        graph,
        block_rows,
        &layer.query_projection,
        &layer.query_head_norm_gain,
        &inputs.block_rotary_cosines,
        &inputs.block_rotary_sines,
        shape.attention_head_count,
        shape,
        encoding,
    )?;
    let block_keys = project_normalized_rotated_heads(
        graph,
        block_rows,
        &layer.key_projection,
        &layer.key_head_norm_gain,
        &inputs.block_rotary_cosines,
        &inputs.block_rotary_sines,
        shape.key_value_head_count,
        shape,
        encoding,
    )?;
    let block_values =
        drafter_linear_conv1x1(graph, block_rows, &layer.value_projection, encoding)?;

    let context_mask = match layer_kind {
        DrafterLayerAttentionKind::SlidingWindow => inputs
            .sliding_context_mask
            .as_ref()
            .expect("sliding context mask declared for sliding-window drafter layer"),
        DrafterLayerAttentionKind::Full => inputs
            .full_context_mask
            .as_ref()
            .expect("full context mask declared for full-attention drafter layer"),
    };
    let attended_heads = attend_block_to_slot_major_context(
        graph,
        &updated_kv,
        context_mask,
        (&block_queries, &block_keys, &block_values),
        shape,
    )?;
    let scaled_heads = graph.scale(&attended_heads, DRAFTER_RESIDUAL_STREAM_SCALE)?;
    let projected_output =
        drafter_linear_conv1x1(graph, &scaled_heads, &layer.output_projection, encoding)?;
    Ok((projected_output, state_anchor))
}

#[allow(clippy::too_many_arguments)]
fn project_normalized_rotated_heads(
    graph: &mut MilGraph,
    rows: &GraphValue,
    projection: &super::drafter_weights::DrafterLinearWeight,
    head_norm_gain: &[f32],
    rotary_cosines: &GraphValue,
    rotary_sines: &GraphValue,
    head_count: usize,
    shape: &DFlashDrafterShape,
    encoding: DrafterWeightEncoding,
) -> Result<GraphValue, DFlashDrafterError> {
    let token_count = rows.dimensions()[3];
    let projected = drafter_linear_conv1x1(graph, rows, projection, encoding)?;
    let heads = graph.reshape(
        &projected,
        &[1, head_count, shape.head_dimension, token_count],
    )?;
    let normalized = weighted_root_mean_square_norm(
        graph,
        &heads,
        HEAD_DIM_AXIS,
        head_norm_gain,
        shape.rms_norm_epsilon,
    )?;
    let rotated = rotary_applied(graph, &normalized, rotary_cosines, rotary_sines)?;
    Ok(graph.reshape(
        &rotated,
        &[1, head_count * shape.head_dimension, 1, token_count],
    )?)
}

fn attend_block_to_slot_major_context(
    graph: &mut MilGraph,
    packed_kv: &GraphValue,
    context_mask: &GraphValue,
    (block_queries, block_keys, block_values): (&GraphValue, &GraphValue, &GraphValue),
    shape: &DFlashDrafterShape,
) -> Result<GraphValue, DFlashDrafterError> {
    let groups = shape.key_value_head_count;
    let q_per_g = shape.queries_per_key_value_head();
    let head_dim = shape.head_dimension;
    let block_len = shape.block_size;
    let slot_count = shape.kv_slot_count;
    let query_cols_width = q_per_g * block_len;

    let (ctx_keys, ctx_values) =
        unpack_slot_major_kv(graph, packed_kv, slot_count, groups, head_dim)?;
    let query_grouped = graph.reshape(block_queries, &[groups, q_per_g, head_dim, block_len])?;
    let query_dim_major = graph.transpose(&query_grouped, &[0, 2, 1, 3])?;
    let query_cols = graph.reshape(&query_dim_major, &[groups, head_dim, query_cols_width])?;

    let all_scores = compute_context_and_block_scores(
        graph,
        (&ctx_keys, context_mask, block_keys, &query_cols),
        shape,
    )?;
    let blk_v = graph.reshape(block_values, &[groups, head_dim, block_len])?;
    apply_attention_softmax_and_values(graph, &all_scores, &ctx_values, &blk_v, shape)
}

fn compute_context_and_block_scores(
    graph: &mut MilGraph,
    (ctx_keys, context_mask, block_keys, query_cols): (
        &GraphValue,
        &GraphValue,
        &GraphValue,
        &GraphValue,
    ),
    shape: &DFlashDrafterShape,
) -> Result<GraphValue, DFlashDrafterError> {
    let groups = shape.key_value_head_count;
    let q_per_g = shape.queries_per_key_value_head();
    let head_dim = shape.head_dimension;
    let block_len = shape.block_size;
    let slot_count = shape.kv_slot_count;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let ctx_dots = graph.matmul(ctx_keys, query_cols, false, false)?;
    let ctx_scaled = graph.scale(&ctx_dots, scale)?;
    let ctx_scores = graph.reshape(&ctx_scaled, &[groups, slot_count, q_per_g, block_len])?;
    let ctx_scores_masked = graph.binary(BinaryOperation::Add, &ctx_scores, context_mask)?;

    let blk_k = graph.reshape(block_keys, &[groups, head_dim, block_len])?;
    let blk_dots = graph.matmul(&blk_k, query_cols, true, false)?;
    let blk_scaled = graph.scale(&blk_dots, scale)?;
    let mut blk_scores = graph.reshape(&blk_scaled, &[groups, block_len, q_per_g, block_len])?;
    if shape.block_is_causal && block_len > 1 {
        blk_scores = apply_block_causal_mask(graph, &blk_scores, block_len)?;
    }
    Ok(graph.concat(&[&ctx_scores_masked, &blk_scores], KEY_AXIS)?)
}

fn apply_attention_softmax_and_values(
    graph: &mut MilGraph,
    all_scores: &GraphValue,
    ctx_values: &GraphValue,
    blk_v: &GraphValue,
    shape: &DFlashDrafterShape,
) -> Result<GraphValue, DFlashDrafterError> {
    let groups = shape.key_value_head_count;
    let q_per_g = shape.queries_per_key_value_head();
    let head_dim = shape.head_dimension;
    let block_len = shape.block_size;
    let slot_count = shape.kv_slot_count;
    let query_cols_width = q_per_g * block_len;

    let weights = graph.softmax(all_scores, KEY_AXIS as i32)?;
    let ctx_weights = graph.slice_axis(&weights, KEY_AXIS, 0, slot_count)?;
    let blk_weights = graph.slice_axis(&weights, KEY_AXIS, slot_count, block_len)?;

    let ctx_weight_cols = graph.reshape(&ctx_weights, &[groups, slot_count, query_cols_width])?;
    let from_ctx = graph.matmul(ctx_values, &ctx_weight_cols, true, false)?;
    let blk_weight_cols = graph.reshape(&blk_weights, &[groups, block_len, query_cols_width])?;
    let from_blk = graph.matmul(blk_v, &blk_weight_cols, false, false)?;
    let attended = graph.binary(BinaryOperation::Add, &from_ctx, &from_blk)?;

    let dim_major = graph.reshape(&attended, &[groups, head_dim, q_per_g, block_len])?;
    let head_major = graph.transpose(&dim_major, &[0, 2, 1, 3])?;
    Ok(graph.reshape(&head_major, &[1, shape.query_channels(), 1, block_len])?)
}

fn apply_block_causal_mask(
    graph: &mut MilGraph,
    block_scores: &GraphValue,
    block_len: usize,
) -> Result<GraphValue, DFlashDrafterError> {
    let mut causal_values = vec![0.0_f32; block_len * block_len];
    for key_index in 0..block_len {
        for query_index in 0..key_index {
            causal_values[key_index * block_len + query_index] = MASKED_SCORE;
        }
    }
    let mask = graph.fp16_constant(
        &[1, block_len, 1, block_len],
        &f32_slice_to_f16_bits(&causal_values),
    )?;
    Ok(graph.binary(BinaryOperation::Add, block_scores, &mask)?)
}
