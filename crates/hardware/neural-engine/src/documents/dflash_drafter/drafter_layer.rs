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

/// Exact power-of-two (`2^-4`) residual-stream scale factor applied across
/// DFlash2 drafter layers so BF16-trained drafters with massive residual/MLP
/// outlier channels (e.g. `Qwen3.5-9B-DFlash2`, peaking near `~150,000` in
/// Layer 0 `down_proj` + residual stream) stay safely below FP16's `65,504`
/// ceiling while keeping `sqrt(1e-6) * s = 6.25e-5` strictly above FP16's
/// smallest normal (`6.1035e-5`). Scaling the inputs to `o_proj` and
/// `down_proj` instead of their quantized weights preserves full INT8 weight
/// precision and matches FP32 within `cosine = 0.999997`.
pub(super) const DRAFTER_RESIDUAL_STREAM_SCALE: f32 = 0.0625;

pub(super) fn scaled_rms_norm_epsilon(base_epsilon: f32) -> f32 {
    base_epsilon * DRAFTER_RESIDUAL_STREAM_SCALE * DRAFTER_RESIDUAL_STREAM_SCALE
}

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
    is_first_layer: bool,
) -> Result<(GraphValue, GraphValue), DFlashDrafterError> {
    // Keep Layer 0's input norm on unscaled `block_embeddings` so tiny token
    // embeddings (`rms ~ 0.005`) never fall into FP16 subnormals before norm.
    let input_epsilon = if is_first_layer {
        shape.rms_norm_epsilon
    } else {
        scaled_rms_norm_epsilon(shape.rms_norm_epsilon)
    };
    let norm_attn = weighted_root_mean_square_norm(
        graph,
        block_rows,
        CHANNEL_AXIS,
        &layer.input_norm_gain,
        input_epsilon,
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
    let scaled_residual = if is_first_layer {
        graph.scale(block_rows, DRAFTER_RESIDUAL_STREAM_SCALE)?
    } else {
        block_rows.clone()
    };
    let after_attention = graph.binary(BinaryOperation::Add, &scaled_residual, &attn_out)?;

    let post_epsilon = scaled_rms_norm_epsilon(shape.rms_norm_epsilon);
    let norm_mlp = weighted_root_mean_square_norm(
        graph,
        &after_attention,
        CHANNEL_AXIS,
        &layer.post_attention_norm_gain,
        post_epsilon,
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
    let scaled_gated = graph.scale(&gated, DRAFTER_RESIDUAL_STREAM_SCALE)?;
    drafter_linear_conv1x1(graph, &scaled_gated, &layer.down_projection, encoding)
}
