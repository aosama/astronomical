use super::{decoder_mlp_residual, gated_intermediate};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::decoder_layer::test_layer_weights::{HIDDEN, TinyLayer, tiny_layer_shape};
use crate::documents::mil_graph::MilGraph;
use crate::graph_interface::GraphFeature;

#[test]
fn should_add_the_mlp_to_the_residual_stream_in_its_shape() {
    let tiny_layer = TinyLayer::new();
    let mut graph = MilGraph::new();
    let residual = graph.input(GraphFeature::new("residual", HIDDEN, 3).expect("feature"));

    let layer_outputs = decoder_mlp_residual(
        &mut graph,
        &residual,
        &tiny_layer.weights().mlp,
        tiny_layer_shape(3),
    )
    .expect("the MLP builds");

    assert_eq!(layer_outputs.dimensions(), [1, HIDDEN, 1, 3]);
}

#[test]
fn should_refuse_a_down_projection_that_reads_the_wrong_width() {
    let tiny_layer = TinyLayer::new();
    let mut weights = tiny_layer.weights().mlp;
    let narrow_down =
        [crate::documents::decoder_layer::test_layer_weights::ternary_tables(HIDDEN, 4)];
    weights.down = &narrow_down;
    let mut graph = MilGraph::new();
    let residual = graph.input(GraphFeature::new("residual", HIDDEN, 1).expect("feature"));

    let refused = decoder_mlp_residual(&mut graph, &residual, &weights, tiny_layer_shape(1));

    assert!(matches!(
        refused,
        Err(DecoderLayerError::ProjectionPartsMismatch {
            weight_name: "down",
            ..
        })
    ));
}

#[test]
fn should_halve_the_stacked_gate_and_up_rows_into_their_product() {
    let mut graph = MilGraph::new();
    let gate_and_up = graph.input(GraphFeature::new("gate_and_up", 12, 3).expect("feature"));

    let gated = gated_intermediate(&mut graph, &gate_and_up, 6).expect("the product builds");

    assert_eq!(gated.dimensions(), [1, 6, 1, 3]);
}
