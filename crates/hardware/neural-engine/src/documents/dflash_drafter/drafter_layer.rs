//! One full DFlash2 drafter transformer layer in pure 4D MIL:
//!
//! 1. `RMSNorm -> dynamic_conv(stage 0) -> GQA cross+self attention -> dynamic_conv(stage 1) -> residual`
//! 2. `RMSNorm -> dynamic_conv(stage 0) -> accurate SwiGLU MLP -> dynamic_conv(stage 1) -> residual`

use super::drafter_attention::{DrafterRoundAttentionInputs, drafter_layer_attention};
use super::drafter_shape::{
    DFlashDrafterError, DFlashDrafterShape, DrafterLayerAttentionKind, DrafterWeightEncoding,
};
use super::drafter_weights::{DrafterLayerWeights, drafter_linear_conv1x1};
use super::dynamic_convolution::{
    convolve_drafter_sublayer_input, convolve_drafter_sublayer_output,
};
use crate::documents::decoder_layer::accurate_activations::accurate_silu;
use crate::documents::decoder_layer::root_mean_square_norm::weighted_root_mean_square_norm;
use crate::documents::mil_graph::{GraphStateHandle, GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;

const CHANNEL_AXIS: usize = 1;

/// Emits one complete DFlash2 drafter layer, returning `(next_block_rows, kv_state_anchor)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_dflash_drafter_layer(
    graph: &mut MilGraph,
    block_rows: &GraphValue,
    kv_state: &GraphStateHandle,
    attention_inputs: &DrafterRoundAttentionInputs,
    layer: &DrafterLayerWeights,
    layer_kind: DrafterLayerAttentionKind,
    shape: &DFlashDrafterShape,
    encoding: DrafterWeightEncoding,
) -> Result<(GraphValue, GraphValue), DFlashDrafterError> {
    let norm_attn = weighted_root_mean_square_norm(
        graph,
        block_rows,
        CHANNEL_AXIS,
        &layer.input_norm_gain,
        shape.rms_norm_epsilon,
    )?;
    let attn_in =
        convolve_drafter_sublayer_input(graph, &norm_attn, &layer.attention_conv, shape, encoding)?;
    let (attended, state_anchor) = drafter_layer_attention(
        graph,
        kv_state,
        &attn_in.convolved_rows,
        attention_inputs,
        layer,
        layer_kind,
        shape,
        encoding,
    )?;
    let attn_out = convolve_drafter_sublayer_output(
        graph,
        &attended,
        &attn_in.predicted_kernels,
        &layer.attention_conv,
        shape,
    )?;
    let after_attention = graph.binary(BinaryOperation::Add, block_rows, &attn_out)?;

    let norm_mlp = weighted_root_mean_square_norm(
        graph,
        &after_attention,
        CHANNEL_AXIS,
        &layer.post_attention_norm_gain,
        shape.rms_norm_epsilon,
    )?;
    let mlp_in =
        convolve_drafter_sublayer_input(graph, &norm_mlp, &layer.mlp_conv, shape, encoding)?;
    let mlp_raw = write_drafter_swiglu_mlp(graph, &mlp_in.convolved_rows, layer, encoding)?;
    let mlp_out = convolve_drafter_sublayer_output(
        graph,
        &mlp_raw,
        &mlp_in.predicted_kernels,
        &layer.mlp_conv,
        shape,
    )?;
    let next_block_rows = graph.binary(BinaryOperation::Add, &after_attention, &mlp_out)?;
    Ok((next_block_rows, state_anchor))
}

fn write_drafter_swiglu_mlp(
    graph: &mut MilGraph,
    activations: &GraphValue,
    layer: &DrafterLayerWeights,
    encoding: DrafterWeightEncoding,
) -> Result<GraphValue, DFlashDrafterError> {
    let gate_pre = drafter_linear_conv1x1(graph, activations, &layer.gate_projection, encoding)?;
    let up = drafter_linear_conv1x1(graph, activations, &layer.up_projection, encoding)?;
    let gate = accurate_silu(graph, &gate_pre)?;
    let gated = graph.binary(BinaryOperation::Multiply, &gate, &up)?;
    drafter_linear_conv1x1(graph, &gated, &layer.down_projection, encoding)
}
