use super::{root_mean_square_normalized, weighted_root_mean_square_norm};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::mil_graph::MilGraph;
use crate::graph_interface::GraphFeature;

#[test]
fn should_keep_the_shape_when_normalizing_channels() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 2048, 5).expect("feature"));

    let normalized = weighted_root_mean_square_norm(&mut graph, &x, 1, &[1.0; 2048], 1.0e-6)
        .expect("the norm builds");

    assert_eq!(normalized.dimensions(), [1, 2048, 1, 5]);
}

#[test]
fn should_normalize_each_head_along_an_inner_axis() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 32, 3).expect("feature"));
    let per_head = graph.reshape(&x, &[1, 4, 8, 3]).expect("reshape");

    let normalized =
        root_mean_square_normalized(&mut graph, &per_head, 2, 1.0e-6).expect("the norm builds");

    assert_eq!(normalized.dimensions(), [1, 4, 8, 3]);
}

#[test]
fn should_refuse_a_gain_that_does_not_match_the_axis() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 1).expect("feature"));

    let refused = weighted_root_mean_square_norm(&mut graph, &x, 1, &[1.0; 7], 1.0e-6);

    assert!(matches!(
        refused,
        Err(DecoderLayerError::WeightLength {
            expected: 8,
            actual: 7,
            ..
        })
    ));
}
