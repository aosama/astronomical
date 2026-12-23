//! Several decoder layers as one ML Program.
//!
//! The next layer reads the previous layer's output inside the program. Each
//! layer still has its own state features, because that state has to survive
//! from one token to the next. A prompt block and one reply token are
//! different programs. On a Bonsai 2B reply, four layers in one program cost
//! about 3.5 times one layer, so the whole-model path still writes one
//! program per layer.

use super::attention_layer::{AttentionFeatureNames, AttentionLayerWeights, write_attention_layer};
use super::deltanet_layer::{
    DeltaNetFeatureNames, DeltaNetLayerWeights, DeltaNetLayerWrite, LayerStageOutputs,
    write_deltanet_layer,
};
use super::layer_error::DecoderLayerError;
use super::layer_interface::{LAYER_OUTPUTS_NAME, declare_hidden_states};
use super::layer_shape::{AttentionMixerShape, DecoderLayerShape, DeltaNetMixerShape};
use super::residual_scale::ResidualStreamScale;
use crate::documents::mil_graph::{GraphValue, MilGraph};

/// One DeltaNet layer inside a stacked program.
pub struct StackedDeltaNetLayer<'weights> {
    pub mixer_shape: DeltaNetMixerShape,
    pub weights: DeltaNetLayerWeights<'weights>,
    pub stage_outputs: LayerStageOutputs,
    /// See [`write_deltanet_layer`]. Off unless a placement check says the
    /// program leaves the Neural Engine without the extra output.
    pub publish_recurrence_output: bool,
}

/// One full-attention layer inside a stacked program.
pub struct StackedAttentionLayer<'weights> {
    pub mixer_shape: AttentionMixerShape,
    pub weights: AttentionLayerWeights<'weights>,
}

/// One layer of a stacked program, in model order.
pub enum StackedDecoderLayer<'weights> {
    DeltaNet(StackedDeltaNetLayer<'weights>),
    Attention(StackedAttentionLayer<'weights>),
}

/// One program whose residual stream runs through `layers` in order.
/// State features are named with the layer's index in `layers`.
pub fn stacked_decoder_graph(
    layer_shape: DecoderLayerShape,
    layers: &[StackedDecoderLayer<'_>],
) -> Result<MilGraph, DecoderLayerError> {
    stacked_decoder_graph_with_residual_scale(layer_shape, layers, ResidualStreamScale::IDENTITY)
}

/// Same as [`stacked_decoder_graph`], with a constant residual-stream scale
/// factor `residual_scale` applied to every mixer and MLP residual addition.
pub fn stacked_decoder_graph_with_residual_scale(
    layer_shape: DecoderLayerShape,
    layers: &[StackedDecoderLayer<'_>],
    residual_scale: ResidualStreamScale,
) -> Result<MilGraph, DecoderLayerError> {
    if layers.is_empty() {
        return Err(DecoderLayerError::EmptyDecoderStack);
    }
    let mut graph = MilGraph::new();
    graph.set_residual_stream_scale(residual_scale);
    let mut hidden_states = declare_hidden_states(&mut graph, layer_shape)?;
    for (layer_index, layer) in layers.iter().enumerate() {
        hidden_states = append_layer(&mut graph, &hidden_states, layer_index, layer, layer_shape)?;
    }
    graph.output(LAYER_OUTPUTS_NAME, &hidden_states)?;
    Ok(graph)
}

fn append_layer(
    graph: &mut MilGraph,
    hidden_states: &GraphValue,
    layer_index: usize,
    layer: &StackedDecoderLayer<'_>,
    layer_shape: DecoderLayerShape,
) -> Result<GraphValue, DecoderLayerError> {
    match layer {
        StackedDecoderLayer::DeltaNet(deltanet) => write_deltanet_layer(
            graph,
            hidden_states,
            &DeltaNetLayerWrite {
                names: DeltaNetFeatureNames::indexed(layer_index),
                stage_layer_index: Some(layer_index),
                layer_shape,
                mixer_shape: deltanet.mixer_shape,
                weights: deltanet.weights,
                stage_outputs: deltanet.stage_outputs,
                publish_recurrence_output: deltanet.publish_recurrence_output,
            },
        ),
        StackedDecoderLayer::Attention(attention) => write_attention_layer(
            graph,
            hidden_states,
            &AttentionFeatureNames::indexed(layer_index),
            layer_shape,
            attention.mixer_shape,
            &attention.weights,
        ),
    }
}

#[cfg(test)]
#[path = "stacked_decoder_tests.rs"]
mod tests;
