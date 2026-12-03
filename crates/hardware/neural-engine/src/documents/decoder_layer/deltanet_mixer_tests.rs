use super::{DeltaNetMixerState, VALUE_GAIN, deltanet_mixer, gated_head_norm, recurrence_gain};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::decoder_layer::test_layer_weights::{
    HIDDEN, TINY_MIXER_SHAPE, TinyLayer, tiny_layer_shape,
};
use crate::documents::gated_delta_layout::GatedDeltaHeads;
use crate::documents::mil_graph::MilGraph;
use crate::graph_interface::GraphFeature;

fn empty_state(graph: &mut MilGraph) -> DeltaNetMixerState {
    DeltaNetMixerState {
        convolution_window: graph.input(GraphFeature::new("window", 12, 1).expect("feature")),
        recurrent_state: graph.input(GraphFeature::new("recurrent_state", 4, 4).expect("feature")),
    }
}

#[test]
fn should_hand_on_the_window_the_next_program_reads() {
    let tiny_layer = TinyLayer::new();
    let mut graph = MilGraph::new();
    let normalized = graph.input(GraphFeature::new("normalized", HIDDEN, 4).expect("feature"));
    let state = empty_state(&mut graph);

    let mixer_outputs = deltanet_mixer(
        &mut graph,
        &normalized,
        &state,
        &tiny_layer.weights().mixer,
        (tiny_layer_shape(4), TINY_MIXER_SHAPE),
    )
    .expect("the mixer builds");

    assert_eq!(mixer_outputs.mixed.dimensions(), [1, HIDDEN, 1, 4]);
    assert_eq!(
        mixer_outputs.next_convolution_window.dimensions(),
        [1, 12, 1, 1]
    );
    assert_eq!(mixer_outputs.recurrence_outputs.dimensions(), [1, 4, 1, 4]);
}

#[test]
fn should_refuse_a_decay_rate_per_head_that_is_missing() {
    let mut tiny_layer = TinyLayer::new();
    tiny_layer.head_values.clear();
    let mut graph = MilGraph::new();
    let normalized = graph.input(GraphFeature::new("normalized", HIDDEN, 2).expect("feature"));
    let state = empty_state(&mut graph);

    let refused = deltanet_mixer(
        &mut graph,
        &normalized,
        &state,
        &tiny_layer.weights().mixer,
        (tiny_layer_shape(2), TINY_MIXER_SHAPE),
    );

    assert!(matches!(
        refused,
        Err(DecoderLayerError::WeightLength {
            expected: 1,
            actual: 0,
            ..
        })
    ));
}

#[test]
fn should_carry_the_query_and_value_gains_in_the_recurrence_gain() {
    let heads = GatedDeltaHeads {
        head_count: 16,
        key_dimension: 64,
        value_dimension: 128,
    };

    // Unit-length queries are √64 = 8 times the model's.
    assert_eq!(recurrence_gain(heads), 8.0 * VALUE_GAIN);
    assert_eq!(VALUE_GAIN.log2().fract(), 0.0);
}

#[test]
fn should_keep_the_channels_through_the_gated_head_norm() {
    let heads = GatedDeltaHeads {
        head_count: 2,
        key_dimension: 4,
        value_dimension: 4,
    };
    let mut graph = MilGraph::new();
    let recurrence_outputs = graph.input(GraphFeature::new("outputs", 8, 3).expect("feature"));
    let output_gate = graph.input(GraphFeature::new("gate", 8, 3).expect("feature"));

    let gated = gated_head_norm(
        &mut graph,
        &recurrence_outputs,
        &output_gate,
        &[1.0; 4],
        (heads, 1.0e-6),
    )
    .expect("the norm builds");

    assert_eq!(gated.dimensions(), [1, 8, 1, 3]);
}

#[test]
fn should_refuse_a_head_norm_gain_of_the_wrong_length() {
    let heads = GatedDeltaHeads {
        head_count: 2,
        key_dimension: 4,
        value_dimension: 4,
    };
    let mut graph = MilGraph::new();
    let recurrence_outputs = graph.input(GraphFeature::new("outputs", 8, 3).expect("feature"));
    let output_gate = graph.input(GraphFeature::new("gate", 8, 3).expect("feature"));

    let refused = gated_head_norm(
        &mut graph,
        &recurrence_outputs,
        &output_gate,
        &[1.0; 3],
        (heads, 1.0e-6),
    );

    assert!(matches!(
        refused,
        Err(DecoderLayerError::WeightLength { .. })
    ));
}
