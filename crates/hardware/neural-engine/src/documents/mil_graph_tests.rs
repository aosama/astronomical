use super::{MilGraph, MilGraphError};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::graph_interface::{GraphFeature, GraphInterfaceError};

fn feature(name: &str, channel_count: usize, width: usize) -> GraphFeature {
    GraphFeature::new(name, channel_count, width).expect("a valid feature")
}

#[test]
fn should_declare_every_input_and_output_in_order() {
    let mut graph = MilGraph::new();
    let hidden_states = graph.input(feature("hidden_states", 8, 2));
    let residual = graph.input(feature("residual", 8, 2));
    let summed = graph
        .binary(BinaryOperation::Add, &hidden_states, &residual)
        .expect("same shapes add");
    graph
        .output("next_hidden_states", &summed)
        .expect("a feature-shaped output");

    let (interface, contents) = graph.finish().expect("a complete program");

    assert_eq!(interface.input_index("residual"), Some(1));
    assert_eq!(interface.output_index("next_hidden_states"), Some(0));
    assert!(!contents.model_document.is_empty());
}

#[test]
fn should_refuse_an_output_that_is_not_one_by_channels_by_one_by_width() {
    let mut graph = MilGraph::new();
    let hidden_states = graph.input(feature("hidden_states", 8, 2));
    let reshaped = graph
        .reshape(&hidden_states, &[2, 8])
        .expect("same element count");

    let output_result = graph.output("flattened", &reshaped);

    assert!(matches!(
        output_result,
        Err(MilGraphError::OutputNotFeatureShaped { .. })
    ));
}

#[test]
fn should_refuse_a_program_without_outputs() {
    let mut graph = MilGraph::new();
    graph.input(feature("hidden_states", 8, 2));

    assert!(matches!(
        graph.finish(),
        Err(MilGraphError::Interface(
            GraphInterfaceError::MissingFeatures
        ))
    ));
}

#[test]
fn should_refuse_a_constant_whose_values_do_not_fill_its_shape() {
    let mut graph = MilGraph::new();

    let constant_result = graph.fp16_constant(&[2, 3], &[0; 5]);

    assert!(matches!(
        constant_result,
        Err(MilGraphError::ConstantValueCount {
            expected: 6,
            actual: 5,
            ..
        })
    ));
}

#[test]
fn should_keep_small_constants_in_the_program_and_large_ones_in_the_weight_blob() {
    let mut small_graph = MilGraph::new();
    small_graph
        .fp16_constant(&[64], &[0; 64])
        .expect("a full constant");
    let mut large_graph = MilGraph::new();
    large_graph
        .fp16_constant(&[65], &[0; 65])
        .expect("a full constant");

    let small_blob_bytes = finished_blob_length(small_graph);
    let large_blob_bytes = finished_blob_length(large_graph);

    assert!(large_blob_bytes > small_blob_bytes);
}

fn finished_blob_length(mut graph: MilGraph) -> usize {
    let hidden_states = graph.input(feature("hidden_states", 1, 1));
    graph
        .output("out", &hidden_states)
        .expect("a feature-shaped output");
    graph
        .finish()
        .expect("a complete program")
        .1
        .weight_blob_file
        .len()
}

#[test]
fn should_name_values_uniquely_in_the_order_they_are_made() {
    let mut graph = MilGraph::new();

    let first_scalar = graph.fp16_scalar(1.0);
    let second_scalar = graph.fp16_scalar(2.0);

    assert_eq!(first_scalar.name(), "v0");
    assert_eq!(second_scalar.name(), "v1");
    assert!(first_scalar.dimensions().is_empty());
}
