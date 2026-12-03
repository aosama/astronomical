use super::{
    SMALL_INPUT_GAIN, amplified_lookup_table_projection, dense_projection, lookup_table_projection,
};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::decoder_layer::test_layer_weights::ternary_tables;
use crate::documents::mil_graph::MilGraph;
use crate::graph_interface::GraphFeature;

#[test]
fn should_sum_contraction_parts_into_the_whole_projection() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 12, 2).expect("feature"));
    let parts = [ternary_tables(6, 8), ternary_tables(6, 4)];

    let projected =
        lookup_table_projection(&mut graph, &x, "test", &parts, 6).expect("parts cover inputs");

    assert_eq!(projected.dimensions(), [1, 6, 1, 2]);
}

#[test]
fn should_refuse_parts_that_do_not_cover_every_input() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 12, 2).expect("feature"));
    let parts = [ternary_tables(6, 8)];

    let refused = lookup_table_projection(&mut graph, &x, "test", &parts, 6);

    assert!(matches!(
        refused,
        Err(DecoderLayerError::ProjectionPartsMismatch {
            covered_inputs: 8,
            expected_inputs: 12,
            ..
        })
    ));
}

#[test]
fn should_refuse_parts_with_another_output_width_and_an_empty_list() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 1).expect("feature"));

    let wrong_width = lookup_table_projection(&mut graph, &x, "test", &[ternary_tables(4, 8)], 6);
    let no_parts = lookup_table_projection(&mut graph, &x, "test", &[], 6);

    assert!(matches!(
        wrong_width,
        Err(DecoderLayerError::ProjectionPartsMismatch { .. })
    ));
    assert!(matches!(
        no_parts,
        Err(DecoderLayerError::ProjectionPartsMismatch { .. })
    ));
}

#[test]
fn should_project_a_dense_weight_and_refuse_one_of_the_wrong_size() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 3).expect("feature"));

    let projected = dense_projection(&mut graph, &x, "dense", &[0.5; 16], 2).expect("fits");
    let refused = dense_projection(&mut graph, &x, "dense", &[0.5; 15], 2);

    assert_eq!(projected.dimensions(), [1, 2, 1, 3]);
    assert!(matches!(
        refused,
        Err(DecoderLayerError::WeightLength { expected: 16, .. })
    ));
}

#[test]
fn should_keep_the_shape_and_add_two_scales_for_an_amplified_projection() {
    let mut plain_graph = MilGraph::new();
    let plain_input = plain_graph.input(GraphFeature::new("x", 8, 2).expect("feature"));
    lookup_table_projection(
        &mut plain_graph,
        &plain_input,
        "test",
        &[ternary_tables(6, 8)],
        6,
    )
    .expect("the projection builds");
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 2).expect("feature"));

    let projected =
        amplified_lookup_table_projection(&mut graph, &x, "test", &[ternary_tables(6, 8)], 6)
            .expect("the projection builds");

    assert_eq!(projected.dimensions(), [1, 6, 1, 2]);
    assert!(graph.operation_count() > plain_graph.operation_count());
}

#[test]
fn should_use_a_gain_that_scales_and_unscales_without_rounding() {
    // A power of two only moves fp16's exponent.
    assert_eq!(SMALL_INPUT_GAIN.log2().fract(), 0.0);
    assert_eq!((0.1_f32 * SMALL_INPUT_GAIN) / SMALL_INPUT_GAIN, 0.1);
}

#[test]
fn should_refuse_an_amplified_projection_whose_parts_miss_inputs() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 12, 2).expect("feature"));

    let refused =
        amplified_lookup_table_projection(&mut graph, &x, "test", &[ternary_tables(6, 8)], 6);

    assert!(matches!(
        refused,
        Err(DecoderLayerError::ProjectionPartsMismatch { .. })
    ));
}
