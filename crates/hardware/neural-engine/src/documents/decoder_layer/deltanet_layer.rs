//! One Gated DeltaNet decoder layer as one ML Program:
//!
//! ```text
//! r   = x + mixer(rms_norm(x))
//! out = r + mlp(rms_norm(r))
//! ```
//!
//! It takes the residual stream and what the layer continues from (the
//! convolution's window and the recurrent state), and returns the stream and
//! what the next program continues from. A prompt's program reads a whole
//! number of recurrence chunks; a reply's program reads one token, and its
//! recurrence is the one-token step.

use super::decoder_mlp::{DecoderMlpWeights, decoder_mlp_residual};
use super::deltanet_mixer::{
    DeltaNetMixerOutputs, DeltaNetMixerState, DeltaNetMixerWeights, deltanet_mixer,
};
use super::layer_error::DecoderLayerError;
use super::layer_shape::{DecoderLayerShape, DeltaNetMixerShape};
use super::root_mean_square_norm::weighted_root_mean_square_norm;
use crate::documents::gated_delta_layout::{FINAL_STATE_NAME, INITIAL_STATE_NAME};
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::graph_interface::GraphFeature;

pub const HIDDEN_STATES_NAME: &str = "hidden_states";
pub const LAYER_OUTPUTS_NAME: &str = "layer_outputs";
pub const CONVOLUTION_WINDOW_NAME: &str = "convolution_window";
pub const NEXT_CONVOLUTION_WINDOW_NAME: &str = "next_convolution_window";
pub const NORMALIZED_STAGE_NAME: &str = "stage_normalized";
pub const RECURRENCE_STAGE_NAME: &str = "stage_recurrence_outputs";
pub const MIXED_STAGE_NAME: &str = "stage_mixed";
pub const MIXER_RESIDUAL_STAGE_NAME: &str = "stage_mixer_residual";
pub const QUERIES_STAGE_NAME: &str = "stage_queries";
pub const KEYS_STAGE_NAME: &str = "stage_keys";
pub const VALUES_STAGE_NAME: &str = "stage_values";
pub const LOG_DECAYS_STAGE_NAME: &str = "stage_log_decays";
pub const UPDATE_RATES_STAGE_NAME: &str = "stage_update_rates";

/// Whether a program also returns its intermediate stages, so a journey can
/// find the stage where fp16 on the Neural Engine drifts from the reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerStageOutputs {
    LayerOnly,
    EveryStage,
}

const CHANNEL_AXIS: usize = 1;

/// Every weight of one DeltaNet decoder layer.
#[derive(Clone, Copy, Debug)]
pub struct DeltaNetLayerWeights<'weights> {
    pub input_norm_gain: &'weights [f32],
    pub mixer: DeltaNetMixerWeights<'weights>,
    pub mlp: DecoderMlpWeights<'weights>,
}

/// Writes the program for one DeltaNet layer over `layer_shape.token_count` tokens.
pub fn deltanet_layer_graph(
    layer_shape: DecoderLayerShape,
    mixer_shape: DeltaNetMixerShape,
    weights: &DeltaNetLayerWeights<'_>,
    stage_outputs: LayerStageOutputs,
) -> Result<MilGraph, DecoderLayerError> {
    let mut graph = MilGraph::new();
    let heads = mixer_shape.heads;
    let hidden_states = graph.input(GraphFeature::new(
        HIDDEN_STATES_NAME,
        layer_shape.hidden_channels,
        layer_shape.token_count,
    )?);
    let state = DeltaNetMixerState {
        convolution_window: graph.input(GraphFeature::new(
            CONVOLUTION_WINDOW_NAME,
            mixer_shape.convolution_channels(),
            mixer_shape.convolution_window_width(),
        )?),
        recurrent_state: graph.input(GraphFeature::new(
            INITIAL_STATE_NAME,
            heads.value_channels(),
            heads.key_dimension,
        )?),
    };
    let normalized = weighted_root_mean_square_norm(
        &mut graph,
        &hidden_states,
        CHANNEL_AXIS,
        weights.input_norm_gain,
        layer_shape.rms_norm_epsilon,
    )?;
    let mixer_outputs = deltanet_mixer(
        &mut graph,
        &normalized,
        &state,
        &weights.mixer,
        (layer_shape, mixer_shape),
    )?;
    let mixer_residual =
        graph.binary(BinaryOperation::Add, &hidden_states, &mixer_outputs.mixed)?;
    let layer_outputs =
        decoder_mlp_residual(&mut graph, &mixer_residual, &weights.mlp, layer_shape)?;
    graph.output(LAYER_OUTPUTS_NAME, &layer_outputs)?;
    graph.output(
        NEXT_CONVOLUTION_WINDOW_NAME,
        &mixer_outputs.next_convolution_window,
    )?;
    let final_state = graph.reshape(
        &mixer_outputs.final_state,
        &[1, heads.value_channels(), 1, heads.key_dimension],
    )?;
    graph.output(FINAL_STATE_NAME, &final_state)?;
    // Not a stage report: without this output Core ML merges the recurrence's
    // last reshape into the head norm after it and the Neural Engine then
    // refuses the whole 512-token program, which runs on the CPU instead.
    // Measured one stage output at a time on Bonsai 2B, this is the only one
    // that keeps the program on the Neural Engine (issue #2900, rung 3).
    graph.output(RECURRENCE_STAGE_NAME, &mixer_outputs.recurrence_outputs)?;
    if stage_outputs == LayerStageOutputs::EveryStage {
        declare_stage_outputs(&mut graph, &normalized, &mixer_outputs, &mixer_residual)?;
    }
    Ok(graph)
}

/// The values between the layer's steps, for a journey that looks for the
/// step where the Neural Engine drifts from the reference.
fn declare_stage_outputs(
    graph: &mut MilGraph,
    normalized: &GraphValue,
    mixer_outputs: &DeltaNetMixerOutputs,
    mixer_residual: &GraphValue,
) -> Result<(), DecoderLayerError> {
    let recurrence_inputs = &mixer_outputs.recurrence_inputs;
    for (stage_name, stage_value) in [
        (NORMALIZED_STAGE_NAME, normalized),
        (MIXED_STAGE_NAME, &mixer_outputs.mixed),
        (MIXER_RESIDUAL_STAGE_NAME, mixer_residual),
        (QUERIES_STAGE_NAME, &recurrence_inputs.queries),
        (KEYS_STAGE_NAME, &recurrence_inputs.keys),
        (VALUES_STAGE_NAME, &recurrence_inputs.values),
        (LOG_DECAYS_STAGE_NAME, &recurrence_inputs.log_decays),
        (UPDATE_RATES_STAGE_NAME, &recurrence_inputs.update_rates),
    ] {
        graph.output(stage_name, stage_value)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "deltanet_layer_tests.rs"]
mod tests;
