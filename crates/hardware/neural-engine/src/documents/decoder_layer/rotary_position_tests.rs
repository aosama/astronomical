use super::{rotary_applied, rotary_tables};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::mil_graph::MilGraph;
use crate::graph_interface::GraphFeature;

fn assert_close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() < 1.0e-6,
        "{actual} is not {expected}"
    );
}

#[test]
fn should_hold_no_turn_at_position_zero() {
    let tables = rotary_tables(0, 1, 2, 100.0);

    assert_eq!(tables.cosines, [1.0, 1.0]);
    assert_eq!(tables.sines, [0.0, 0.0]);
}

#[test]
fn should_give_each_pair_its_own_frequency_and_each_token_its_position() {
    // Two pairs: frequencies 1 and 100^(−1/2); tokens at positions 5 and 6.
    let tables = rotary_tables(5, 2, 2, 100.0);

    assert_close(tables.cosines[0], 5.0_f32.cos());
    assert_close(tables.cosines[1], 6.0_f32.cos());
    assert_close(tables.sines[2], 0.5_f32.sin());
    assert_close(tables.sines[3], 0.6_f32.sin());
}

#[test]
fn should_hold_nothing_for_no_tokens() {
    let tables = rotary_tables(3, 0, 2, 100.0);

    assert!(tables.cosines.is_empty() && tables.sines.is_empty());
}

#[test]
fn should_keep_the_heads_shape_when_only_some_dimensions_turn() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 16, 3).expect("feature"));
    let heads = graph.reshape(&x, &[1, 2, 8, 3]).expect("reshape");
    let cosines = graph.input(GraphFeature::new("cosines", 2, 3).expect("feature"));
    let sines = graph.input(GraphFeature::new("sines", 2, 3).expect("feature"));

    let turned = rotary_applied(&mut graph, &heads, &cosines, &sines).expect("the turn builds");

    assert_eq!(turned.dimensions(), [1, 2, 8, 3]);
}

#[test]
fn should_turn_a_head_whose_every_dimension_is_rotary() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 3).expect("feature"));
    let heads = graph.reshape(&x, &[1, 2, 4, 3]).expect("reshape");
    let cosines = graph.input(GraphFeature::new("cosines", 2, 3).expect("feature"));
    let sines = graph.input(GraphFeature::new("sines", 2, 3).expect("feature"));

    let turned = rotary_applied(&mut graph, &heads, &cosines, &sines).expect("the turn builds");

    assert_eq!(turned.dimensions(), [1, 2, 4, 3]);
}

#[test]
fn should_refuse_more_rotary_dimensions_than_a_head_holds() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 3).expect("feature"));
    let heads = graph.reshape(&x, &[1, 2, 4, 3]).expect("reshape");
    let cosines = graph.input(GraphFeature::new("cosines", 3, 3).expect("feature"));
    let sines = graph.input(GraphFeature::new("sines", 3, 3).expect("feature"));

    let refused = rotary_applied(&mut graph, &heads, &cosines, &sines);

    assert!(matches!(
        refused,
        Err(DecoderLayerError::RotaryDimensionsOutsideHead {
            rotary_dimension: 6,
            head_dimension: 4,
        })
    ));
}
