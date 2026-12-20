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
use super::feature_names::layer_feature_name;
use super::layer_error::DecoderLayerError;
use super::layer_interface::{
    LAYER_OUTPUTS_NAME, declare_hidden_states, layer_after_mixer, normalized_hidden_states,
};
use super::layer_shape::{AttentionMixerShape, DecoderLayerShape};
use crate::documents::mil_graph::{GraphValue, MilGraph};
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

/// Names of one attention layer's position and context features.
pub struct AttentionFeatureNames {
    pub rotary_cosines: String,
    pub rotary_sines: String,
    pub context_keys: String,
    pub context_values: String,
    pub context_mask: String,
    pub new_keys: String,
    pub new_values: String,
}

impl AttentionFeatureNames {
    /// The names a one-layer program already publishes.
    #[must_use]
    pub fn unindexed() -> Self {
        Self {
            rotary_cosines: ROTARY_COSINES_NAME.to_owned(),
            rotary_sines: ROTARY_SINES_NAME.to_owned(),
            context_keys: CONTEXT_KEYS_NAME.to_owned(),
            context_values: CONTEXT_VALUES_NAME.to_owned(),
            context_mask: CONTEXT_MASK_NAME.to_owned(),
            new_keys: NEW_KEYS_NAME.to_owned(),
            new_values: NEW_VALUES_NAME.to_owned(),
        }
    }

    /// The same stems with `_layer_index`, unique inside a stacked program.
    #[must_use]
    pub fn indexed(layer_index: usize) -> Self {
        Self {
            rotary_cosines: layer_feature_name(ROTARY_COSINES_NAME, layer_index),
            rotary_sines: layer_feature_name(ROTARY_SINES_NAME, layer_index),
            context_keys: layer_feature_name(CONTEXT_KEYS_NAME, layer_index),
            context_values: layer_feature_name(CONTEXT_VALUES_NAME, layer_index),
            context_mask: layer_feature_name(CONTEXT_MASK_NAME, layer_index),
            new_keys: layer_feature_name(NEW_KEYS_NAME, layer_index),
            new_values: layer_feature_name(NEW_VALUES_NAME, layer_index),
        }
    }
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
    let hidden_states = declare_hidden_states(&mut graph, layer_shape)?;
    let layer_outputs = write_attention_layer(
        &mut graph,
        &hidden_states,
        &AttentionFeatureNames::unindexed(),
        layer_shape,
        mixer_shape,
        weights,
    )?;
    graph.output(LAYER_OUTPUTS_NAME, &layer_outputs)?;
    Ok(graph)
}

/// Appends one attention layer onto `graph`, reading `hidden_states` and
/// returning the layer's output without declaring it.
pub fn write_attention_layer(
    graph: &mut MilGraph,
    hidden_states: &GraphValue,
    names: &AttentionFeatureNames,
    layer_shape: DecoderLayerShape,
    mixer_shape: AttentionMixerShape,
    weights: &AttentionLayerWeights<'_>,
) -> Result<GraphValue, DecoderLayerError> {
    let normalized = normalized_hidden_states(
        graph,
        hidden_states,
        weights.input_norm_gain,
        layer_shape.rms_norm_epsilon,
    )?;
    let mixer_inputs = attention_mixer_inputs(graph, names, layer_shape, mixer_shape)?;
    let mixer_outputs = attention_mixer(
        graph,
        &normalized,
        &mixer_inputs,
        &weights.mixer,
        (layer_shape, mixer_shape),
    )?;
    let after_mixer = layer_after_mixer(
        graph,
        hidden_states,
        &mixer_outputs.mixed,
        &weights.mlp,
        layer_shape,
    )?;
    graph.output(&names.new_keys, &mixer_outputs.new_keys)?;
    graph.output(&names.new_values, &mixer_outputs.new_values)?;
    Ok(after_mixer.layer_outputs)
}

fn attention_mixer_inputs(
    graph: &mut MilGraph,
    names: &AttentionFeatureNames,
    layer_shape: DecoderLayerShape,
    mixer_shape: AttentionMixerShape,
) -> Result<AttentionMixerInputs, DecoderLayerError> {
    let token_count = layer_shape.token_count;
    Ok(AttentionMixerInputs {
        rotary_cosines: graph.input(GraphFeature::new(
            &names.rotary_cosines,
            mixer_shape.rotary_pair_count(),
            token_count,
        )?),
        rotary_sines: graph.input(GraphFeature::new(
            &names.rotary_sines,
            mixer_shape.rotary_pair_count(),
            token_count,
        )?),
        context: AttentionContext::inputs_named(
            graph,
            mixer_shape,
            &names.context_keys,
            &names.context_values,
            &names.context_mask,
        )?,
        banked_context: None,
    })
}

#[cfg(test)]
#[path = "attention_layer_tests.rs"]
mod tests;
