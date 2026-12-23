//! What every decoder layer program shares, whatever its mixer: the residual
//! stream in and out, and the two steps around the mixer.
//!
//! ```text
//! r   = x + mixer(rms_norm(x))
//! out = r + mlp(rms_norm(r))
//! ```

use super::decoder_mlp::{DecoderMlpWeights, decoder_mlp_residual};
use super::layer_error::DecoderLayerError;
use super::layer_shape::DecoderLayerShape;
use super::root_mean_square_norm::weighted_root_mean_square_norm;
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::graph_interface::GraphFeature;

pub const HIDDEN_STATES_NAME: &str = "hidden_states";
pub const LAYER_OUTPUTS_NAME: &str = "layer_outputs";

const CHANNEL_AXIS: usize = 1;

/// The stream after the mixer and after the MLP, not yet a program output.
/// A stacked program keeps the MLP output as the next layer's input instead
/// of declaring it, so the residual never leaves the program between layers.
pub(super) struct LayerAfterMixer {
    pub(super) mixer_residual: GraphValue,
    pub(super) layer_outputs: GraphValue,
}

/// Declares the one residual-stream input every decoder program shares.
pub(super) fn declare_hidden_states(
    graph: &mut MilGraph,
    layer_shape: DecoderLayerShape,
) -> Result<GraphValue, DecoderLayerError> {
    Ok(graph.input(GraphFeature::new(
        HIDDEN_STATES_NAME,
        layer_shape.hidden_channels,
        layer_shape.token_count,
    )?))
}

/// The mixer's normalized view of `hidden_states`.
pub(super) fn normalized_hidden_states(
    graph: &mut MilGraph,
    hidden_states: &GraphValue,
    input_norm_gain: &[f32],
    rms_norm_epsilon: f32,
) -> Result<GraphValue, DecoderLayerError> {
    let effective_epsilon = graph
        .residual_stream_scale()
        .effective_rms_norm_epsilon(rms_norm_epsilon);
    weighted_root_mean_square_norm(
        graph,
        hidden_states,
        CHANNEL_AXIS,
        input_norm_gain,
        effective_epsilon,
    )
}

/// Adds the mixer's contribution and runs the MLP. Does not declare an output,
/// so a following layer can read `layer_outputs` inside the same program.
pub(super) fn layer_after_mixer(
    graph: &mut MilGraph,
    hidden_states: &GraphValue,
    mixed: &GraphValue,
    mlp: &DecoderMlpWeights<'_>,
    layer_shape: DecoderLayerShape,
) -> Result<LayerAfterMixer, DecoderLayerError> {
    let residual_scale = graph.residual_stream_scale();
    let mixer_residual = residual_scale.add_scaled_contribution(graph, hidden_states, mixed)?;
    let layer_outputs = decoder_mlp_residual(graph, &mixer_residual, mlp, layer_shape)?;
    Ok(LayerAfterMixer {
        mixer_residual,
        layer_outputs,
    })
}
