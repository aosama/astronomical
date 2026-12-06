use super::MilMultiFunctionProgram;
use crate::documents::mil_graph::{MilGraph, MilGraphError};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::graph_interface::{GraphFeature, GraphInterfaceError, GraphState};
use crate::weights::half_precision::f32_slice_to_f16_bits;

fn build_stateful_projection_function(
    mut graph: MilGraph,
    token_count: usize,
    shared_weights: &[u16],
) -> MilGraph {
    let input = graph.input(GraphFeature::new("activations", 8, token_count).unwrap());
    let accumulator = graph.state(GraphState::new("accumulator", 8, 1).unwrap());
    let weight = graph
        .fp16_weight_blob(&[8, 8, 1, 1], shared_weights)
        .unwrap();
    let projected = graph.convolution(&input, &weight, [0, 0, 0, 0], 1).unwrap();
    let current = graph.read_state(&accumulator);
    let updated = graph
        .binary(BinaryOperation::Add, &projected, &current)
        .unwrap();
    let last_token = graph.slice_axis(&updated, 3, token_count - 1, 1).unwrap();
    graph.write_state(&accumulator, &last_token).unwrap();
    graph.output("projected", &updated).unwrap();
    graph
}

#[test]
fn should_deduplicate_identical_weight_blobs_across_functions() {
    let shared_weights = f32_slice_to_f16_bits(&vec![0.25_f32; 64]);
    let mut program = MilMultiFunctionProgram::new();

    let prompt_graph =
        build_stateful_projection_function(program.start_function(), 4, &shared_weights);
    program.commit_function("prompt_4", prompt_graph).unwrap();
    let blobs_after_first = program.weight_blob_count();

    let reply_graph =
        build_stateful_projection_function(program.start_function(), 1, &shared_weights);
    program.commit_function("reply_1", reply_graph).unwrap();
    let blobs_after_second = program.weight_blob_count();

    let (interfaces, contents) = program.finish("reply_1").unwrap();
    assert_eq!(blobs_after_first, 1);
    assert_eq!(blobs_after_second, 1);
    assert_eq!(interfaces.default_function_name(), "reply_1");
    assert_eq!(interfaces.functions().len(), 2);
    assert!(!contents.model_document.is_empty());
}

#[test]
fn should_refuse_duplicate_function_names() {
    let shared_weights = f32_slice_to_f16_bits(&vec![0.5_f32; 64]);
    let mut program = MilMultiFunctionProgram::new();
    let first = build_stateful_projection_function(program.start_function(), 1, &shared_weights);
    program.commit_function("reply_1", first).unwrap();

    let second = build_stateful_projection_function(program.start_function(), 1, &shared_weights);
    let error = program.commit_function("reply_1", second).unwrap_err();
    assert!(matches!(
        error,
        MilGraphError::Interface(GraphInterfaceError::DuplicateFunctionName(_))
    ));
}

#[test]
fn should_refuse_empty_or_unknown_default_function() {
    assert!(matches!(
        MilMultiFunctionProgram::new().finish("reply_1"),
        Err(MilGraphError::Interface(
            GraphInterfaceError::EmptyFunctions
        ))
    ));

    let shared_weights = f32_slice_to_f16_bits(&vec![0.5_f32; 64]);
    let mut program = MilMultiFunctionProgram::new();
    let reply = build_stateful_projection_function(program.start_function(), 1, &shared_weights);
    program.commit_function("reply_1", reply).unwrap();
    assert!(matches!(
        program.finish("missing"),
        Err(MilGraphError::Interface(
            GraphInterfaceError::UnknownDefaultFunction(_)
        ))
    ));
}
