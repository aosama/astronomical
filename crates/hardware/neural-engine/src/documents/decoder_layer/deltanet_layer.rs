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

use super::decoder_mlp::DecoderMlpWeights;
use super::deltanet_mixer::{
    DeltaNetMixerOutputs, DeltaNetMixerState, DeltaNetMixerWeights, deltanet_mixer,
};
use super::feature_names::layer_feature_name;
use super::layer_error::DecoderLayerError;
pub use super::layer_interface::{HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME};
use super::layer_interface::{declare_hidden_states, layer_after_mixer, normalized_hidden_states};
use super::layer_shape::{DecoderLayerShape, DeltaNetMixerShape};
use crate::documents::gated_delta_layout::{FINAL_STATE_NAME, INITIAL_STATE_NAME};
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::graph_interface::GraphFeature;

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

/// Every weight of one DeltaNet decoder layer.
#[derive(Clone, Copy, Debug)]
pub struct DeltaNetLayerWeights<'weights> {
    pub input_norm_gain: &'weights [f32],
    pub mixer: DeltaNetMixerWeights<'weights>,
    pub mlp: DecoderMlpWeights<'weights>,
}

/// Names of one DeltaNet layer's state features. Unindexed for a program that
/// holds that layer alone; indexed when several layers share a program.
pub struct DeltaNetFeatureNames {
    pub convolution_window: String,
    pub next_convolution_window: String,
    pub initial_state: String,
    pub final_state: String,
    pub recurrence_outputs: String,
}

impl DeltaNetFeatureNames {
    /// The names a one-layer program already publishes.
    #[must_use]
    pub fn unindexed() -> Self {
        Self {
            convolution_window: CONVOLUTION_WINDOW_NAME.to_owned(),
            next_convolution_window: NEXT_CONVOLUTION_WINDOW_NAME.to_owned(),
            initial_state: INITIAL_STATE_NAME.to_owned(),
            final_state: FINAL_STATE_NAME.to_owned(),
            recurrence_outputs: RECURRENCE_STAGE_NAME.to_owned(),
        }
    }

    /// The same stems with `_layer_index`, unique inside a stacked program.
    #[must_use]
    pub fn indexed(layer_index: usize) -> Self {
        Self {
            convolution_window: layer_feature_name(CONVOLUTION_WINDOW_NAME, layer_index),
            next_convolution_window: layer_feature_name(NEXT_CONVOLUTION_WINDOW_NAME, layer_index),
            initial_state: layer_feature_name(INITIAL_STATE_NAME, layer_index),
            final_state: layer_feature_name(FINAL_STATE_NAME, layer_index),
            recurrence_outputs: layer_feature_name(RECURRENCE_STAGE_NAME, layer_index),
        }
    }
}

/// Writes the program for one DeltaNet layer over `layer_shape.token_count` tokens.
pub fn deltanet_layer_graph(
    layer_shape: DecoderLayerShape,
    mixer_shape: DeltaNetMixerShape,
    weights: &DeltaNetLayerWeights<'_>,
    stage_outputs: LayerStageOutputs,
) -> Result<MilGraph, DecoderLayerError> {
    one_deltanet_layer(
        layer_shape,
        mixer_shape,
        weights,
        stage_outputs,
        HadamardForm::ByTokenCount,
    )
}

/// The same layer with every rotation forced to add/subtract stages.
pub fn deltanet_layer_graph_rotating_in_stages(
    layer_shape: DecoderLayerShape,
    mixer_shape: DeltaNetMixerShape,
    weights: &DeltaNetLayerWeights<'_>,
    stage_outputs: LayerStageOutputs,
) -> Result<MilGraph, DecoderLayerError> {
    one_deltanet_layer(
        layer_shape,
        mixer_shape,
        weights,
        stage_outputs,
        HadamardForm::Stages,
    )
}

/// The same layer with every rotation forced to the ±1 matmul.
pub fn deltanet_layer_graph_rotating_by_matmul(
    layer_shape: DecoderLayerShape,
    mixer_shape: DeltaNetMixerShape,
    weights: &DeltaNetLayerWeights<'_>,
    stage_outputs: LayerStageOutputs,
) -> Result<MilGraph, DecoderLayerError> {
    one_deltanet_layer(
        layer_shape,
        mixer_shape,
        weights,
        stage_outputs,
        HadamardForm::Matmul,
    )
}

enum HadamardForm {
    ByTokenCount,
    Stages,
    Matmul,
}

fn one_deltanet_layer(
    layer_shape: DecoderLayerShape,
    mixer_shape: DeltaNetMixerShape,
    weights: &DeltaNetLayerWeights<'_>,
    stage_outputs: LayerStageOutputs,
    hadamard: HadamardForm,
) -> Result<MilGraph, DecoderLayerError> {
    let mut graph = MilGraph::new();
    match hadamard {
        HadamardForm::Stages => graph.use_staged_hadamard(),
        HadamardForm::Matmul => graph.use_matmul_hadamard(),
        HadamardForm::ByTokenCount => {}
    }
    let hidden_states = declare_hidden_states(&mut graph, layer_shape)?;
    let layer_outputs = write_deltanet_layer(
        &mut graph,
        &hidden_states,
        &DeltaNetLayerWrite {
            names: DeltaNetFeatureNames::unindexed(),
            stage_layer_index: None,
            layer_shape,
            mixer_shape,
            weights: *weights,
            stage_outputs,
            publish_recurrence_output: true,
        },
    )?;
    graph.output(LAYER_OUTPUTS_NAME, &layer_outputs)?;
    Ok(graph)
}

/// How one DeltaNet layer is written into a program that may hold others.
pub struct DeltaNetLayerWrite<'weights> {
    pub names: DeltaNetFeatureNames,
    /// Suffixes stage names when the program holds more than this layer.
    pub stage_layer_index: Option<usize>,
    pub layer_shape: DecoderLayerShape,
    pub mixer_shape: DeltaNetMixerShape,
    pub weights: DeltaNetLayerWeights<'weights>,
    pub stage_outputs: LayerStageOutputs,
    /// Keeps the recurrence tensor as its own output. A 512-token one-layer
    /// program fell onto the CPU without it, because Core ML folded the
    /// recurrence's last reshape into the following norm. A stacked reply
    /// program is a different graph, so the caller can leave it off and check
    /// the placement rather than paying for the output on faith.
    pub publish_recurrence_output: bool,
}

/// Appends one DeltaNet layer onto `graph`, reading `hidden_states` and
/// returning the layer's output without declaring it.
pub fn write_deltanet_layer(
    graph: &mut MilGraph,
    hidden_states: &GraphValue,
    write: &DeltaNetLayerWrite<'_>,
) -> Result<GraphValue, DecoderLayerError> {
    let normalized = normalized_hidden_states(
        graph,
        hidden_states,
        write.weights.input_norm_gain,
        write.layer_shape.rms_norm_epsilon,
    )?;
    let state = deltanet_state_inputs(graph, &write.names, write.mixer_shape)?;
    let mixer_outputs = deltanet_mixer(
        graph,
        &normalized,
        &state,
        &write.weights.mixer,
        (write.layer_shape, write.mixer_shape),
    )?;
    let after_mixer = layer_after_mixer(
        graph,
        hidden_states,
        &mixer_outputs.mixed,
        &write.weights.mlp,
        write.layer_shape,
    )?;
    publish_deltanet_carry(
        graph,
        &write.names,
        &mixer_outputs,
        write.mixer_shape,
        write.publish_recurrence_output,
    )?;
    if write.stage_outputs == LayerStageOutputs::EveryStage {
        declare_stage_outputs(
            graph,
            write.stage_layer_index,
            &normalized,
            &mixer_outputs,
            &after_mixer.mixer_residual,
        )?;
    }
    Ok(after_mixer.layer_outputs)
}

fn deltanet_state_inputs(
    graph: &mut MilGraph,
    names: &DeltaNetFeatureNames,
    mixer_shape: DeltaNetMixerShape,
) -> Result<DeltaNetMixerState, DecoderLayerError> {
    let heads = mixer_shape.heads;
    Ok(DeltaNetMixerState {
        convolution_window: graph.input(GraphFeature::new(
            &names.convolution_window,
            mixer_shape.convolution_channels(),
            mixer_shape.convolution_window_width(),
        )?),
        recurrent_state: graph.input(GraphFeature::new(
            &names.initial_state,
            heads.value_channels(),
            heads.key_dimension,
        )?),
    })
}

fn publish_deltanet_carry(
    graph: &mut MilGraph,
    names: &DeltaNetFeatureNames,
    mixer_outputs: &DeltaNetMixerOutputs,
    mixer_shape: DeltaNetMixerShape,
    publish_recurrence_output: bool,
) -> Result<(), DecoderLayerError> {
    let heads = mixer_shape.heads;
    graph.output(
        &names.next_convolution_window,
        &mixer_outputs.next_convolution_window,
    )?;
    let final_state = graph.reshape(
        &mixer_outputs.final_state,
        &[1, heads.value_channels(), 1, heads.key_dimension],
    )?;
    graph.output(&names.final_state, &final_state)?;
    if publish_recurrence_output {
        graph.output(&names.recurrence_outputs, &mixer_outputs.recurrence_outputs)?;
    }
    Ok(())
}

/// The values between the layer's steps, for a journey that looks for the
/// step where the Neural Engine drifts from the reference.
fn declare_stage_outputs(
    graph: &mut MilGraph,
    layer_index: Option<usize>,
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
        let feature_name = match layer_index {
            None => stage_name.to_owned(),
            Some(index) => layer_feature_name(stage_name, index),
        };
        graph.output(&feature_name, stage_value)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "deltanet_layer_tests.rs"]
mod tests;
