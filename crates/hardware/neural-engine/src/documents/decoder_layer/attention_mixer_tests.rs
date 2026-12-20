use super::{AttentionMixerInputs, attention_mixer, gated_attention, split_projections};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::decoder_layer::test_layer_weights::{
    HIDDEN, TinyAttentionLayer, tiny_attention_shape, tiny_layer_shape,
};
use crate::documents::mil_graph::MilGraph;
use crate::graph_interface::GraphFeature;

fn rotary_inputs(graph: &mut MilGraph, token_count: usize) -> AttentionMixerInputs {
    AttentionMixerInputs {
        rotary_cosines: graph.input(GraphFeature::new("cosines", 1, token_count).expect("feature")),
        rotary_sines: graph.input(GraphFeature::new("sines", 1, token_count).expect("feature")),
        context: None,
        banked_context: None,
    }
}

#[test]
fn should_split_the_stacked_rows_into_heads() {
    let mixer_shape = tiny_attention_shape(0);
    let mut graph = MilGraph::new();
    let projected = graph.input(
        GraphFeature::new("projected", mixer_shape.projected_channels(), 3).expect("feature"),
    );

    let projections =
        split_projections(&mut graph, &projected, mixer_shape).expect("the rows split");

    assert_eq!(projections.queries.dimensions(), [1, 2, 4, 3]);
    assert_eq!(projections.output_gate.dimensions(), [1, 8, 1, 3]);
    assert_eq!(projections.keys.dimensions(), [1, 1, 4, 3]);
    assert_eq!(projections.values.dimensions(), [1, 1, 4, 3]);
}

#[test]
fn should_refuse_to_split_too_few_rows() {
    let mixer_shape = tiny_attention_shape(0);
    let mut graph = MilGraph::new();
    let projected = graph.input(GraphFeature::new("projected", 23, 3).expect("feature"));

    let refused = split_projections(&mut graph, &projected, mixer_shape);

    assert!(matches!(refused, Err(DecoderLayerError::Graph(_))));
}

#[test]
fn should_keep_the_shape_through_the_output_gate() {
    let mut graph = MilGraph::new();
    let attended = graph.input(GraphFeature::new("attended", 8, 3).expect("feature"));
    let output_gate = graph.input(GraphFeature::new("gate", 8, 3).expect("feature"));

    let gated = gated_attention(&mut graph, &attended, &output_gate).expect("the gate builds");

    assert_eq!(gated.dimensions(), [1, 8, 1, 3]);
}

#[test]
fn should_return_the_contribution_and_its_tokens_keys_and_values() {
    let tiny_layer = TinyAttentionLayer::new();
    let mut graph = MilGraph::new();
    let normalized = graph.input(GraphFeature::new("normalized", HIDDEN, 3).expect("feature"));
    let inputs = rotary_inputs(&mut graph, 3);

    let outputs = attention_mixer(
        &mut graph,
        &normalized,
        &inputs,
        &tiny_layer.weights().mixer,
        (tiny_layer_shape(3), tiny_attention_shape(0)),
    )
    .expect("the mixer builds");

    assert_eq!(outputs.mixed.dimensions(), [1, HIDDEN, 1, 3]);
    assert_eq!(outputs.new_keys.dimensions(), [1, 4, 1, 3]);
    assert_eq!(outputs.new_values.dimensions(), [1, 4, 1, 3]);
}

#[test]
fn should_refuse_a_query_norm_gain_of_the_wrong_length() {
    let tiny_layer = TinyAttentionLayer::new();
    let mut weights = tiny_layer.weights().mixer;
    weights.query_norm_gain = &tiny_layer.unit_gains[..3];
    let mut graph = MilGraph::new();
    let normalized = graph.input(GraphFeature::new("normalized", HIDDEN, 2).expect("feature"));
    let inputs = rotary_inputs(&mut graph, 2);

    let refused = attention_mixer(
        &mut graph,
        &normalized,
        &inputs,
        &weights,
        (tiny_layer_shape(2), tiny_attention_shape(0)),
    );

    assert!(matches!(
        refused,
        Err(DecoderLayerError::WeightLength {
            weight_name: "query norm gain",
            expected: 4,
            actual: 3,
        })
    ));
}
