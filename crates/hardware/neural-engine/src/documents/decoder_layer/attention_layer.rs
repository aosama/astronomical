//! One full-attention decoder layer as one ML Program:
//!
//! ```text
//! r   = x + mixer(rms_norm(x))
//! out = r + mlp(rms_norm(r))
//! ```
//!
//! It takes the residual stream, the cosines and sines of its tokens'
//! positions and, when written with context slots, the earlier tokens' keys
//! and values with the mask of the slots in use. It returns the stream and
//! its own tokens' keys and values, which the caller writes into the slots a
//! later program reads. One program is written per context size: a prompt's
//! first program has no slots, a reply's program reads one token over a fixed
//! number of them.

use super::attention_mixer::{AttentionMixerInputs, AttentionMixerWeights, attention_mixer};
use super::causal_attention::AttentionContext;
pub use super::causal_attention::{CONTEXT_KEYS_NAME, CONTEXT_MASK_NAME, CONTEXT_VALUES_NAME};
use super::decoder_mlp::DecoderMlpWeights;
use super::layer_error::DecoderLayerError;
use super::layer_interface::{ResidualStreamInput, residual_stream_input, residual_stream_output};
use super::layer_shape::{AttentionMixerShape, DecoderLayerShape};
use crate::documents::mil_graph::MilGraph;
use crate::graph_interface::GraphFeature;

pub const ROTARY_COSINES_NAME: &str = "rotary_cosines";
pub const ROTARY_SINES_NAME: &str = "rotary_sines";
pub const NEW_KEYS_NAME: &str = "new_keys";
pub const NEW_VALUES_NAME: &str = "new_values";

/// Every weight of one full-attention decoder layer.
#[derive(Clone, Copy, Debug)]
pub struct AttentionLayerWeights<'weights> {
    pub input_norm_gain: &'weights [f32],
    pub mixer: AttentionMixerWeights<'weights>,
    pub mlp: DecoderMlpWeights<'weights>,
}

/// Writes the program for one full-attention layer over
/// `layer_shape.token_count` tokens and `mixer_shape.context_token_count`
/// context slots.
pub fn attention_layer_graph(
    layer_shape: DecoderLayerShape,
    mixer_shape: AttentionMixerShape,
    weights: &AttentionLayerWeights<'_>,
) -> Result<MilGraph, DecoderLayerError> {
    let mut graph = MilGraph::new();
    let token_count = layer_shape.token_count;
    let ResidualStreamInput {
        hidden_states,
        normalized,
    } = residual_stream_input(&mut graph, layer_shape, weights.input_norm_gain)?;
    let mixer_inputs = AttentionMixerInputs {
        rotary_cosines: graph.input(GraphFeature::new(
            ROTARY_COSINES_NAME,
            mixer_shape.rotary_pair_count(),
            token_count,
        )?),
        rotary_sines: graph.input(GraphFeature::new(
            ROTARY_SINES_NAME,
            mixer_shape.rotary_pair_count(),
            token_count,
        )?),
        context: AttentionContext::inputs(&mut graph, mixer_shape)?,
    };
    let mixer_outputs = attention_mixer(
        &mut graph,
        &normalized,
        &mixer_inputs,
        &weights.mixer,
        (layer_shape, mixer_shape),
    )?;
    residual_stream_output(
        &mut graph,
        &hidden_states,
        &mixer_outputs.mixed,
        &weights.mlp,
        layer_shape,
    )?;
    graph.output(NEW_KEYS_NAME, &mixer_outputs.new_keys)?;
    graph.output(NEW_VALUES_NAME, &mixer_outputs.new_values)?;
    Ok(graph)
}

#[cfg(test)]
#[path = "attention_layer_tests.rs"]
mod tests;
