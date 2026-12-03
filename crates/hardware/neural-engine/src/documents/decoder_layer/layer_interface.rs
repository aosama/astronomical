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
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::graph_interface::GraphFeature;

pub const HIDDEN_STATES_NAME: &str = "hidden_states";
pub const LAYER_OUTPUTS_NAME: &str = "layer_outputs";

const CHANNEL_AXIS: usize = 1;

/// The residual stream a layer reads, and its normalized form the mixer reads.
pub(super) struct ResidualStreamInput {
    pub(super) hidden_states: GraphValue,
    pub(super) normalized: GraphValue,
}

/// Declares the residual stream input and normalizes it for the mixer.
pub(super) fn residual_stream_input(
    graph: &mut MilGraph,
    layer_shape: DecoderLayerShape,
    input_norm_gain: &[f32],
) -> Result<ResidualStreamInput, DecoderLayerError> {
    let hidden_states = graph.input(GraphFeature::new(
        HIDDEN_STATES_NAME,
        layer_shape.hidden_channels,
        layer_shape.token_count,
    )?);
    let normalized = weighted_root_mean_square_norm(
        graph,
        &hidden_states,
        CHANNEL_AXIS,
        input_norm_gain,
        layer_shape.rms_norm_epsilon,
    )?;
    Ok(ResidualStreamInput {
        hidden_states,
        normalized,
    })
}

/// Adds the mixer's contribution, runs the MLP step and declares the layer's
/// output. Returns `r`, the stream between the two steps.
pub(super) fn residual_stream_output(
    graph: &mut MilGraph,
    hidden_states: &GraphValue,
    mixed: &GraphValue,
    mlp: &DecoderMlpWeights<'_>,
    layer_shape: DecoderLayerShape,
) -> Result<GraphValue, DecoderLayerError> {
    let mixer_residual = graph.binary(BinaryOperation::Add, hidden_states, mixed)?;
    let layer_outputs = decoder_mlp_residual(graph, &mixer_residual, mlp, layer_shape)?;
    graph.output(LAYER_OUTPUTS_NAME, &layer_outputs)?;
    Ok(mixer_residual)
}
