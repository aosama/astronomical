use super::chunked_gated_delta_graph;
use crate::documents::gated_delta_layout::{
    FINAL_STATE_NAME, GatedDeltaChunking, GatedDeltaHeads, INITIAL_STATE_NAME, KEYS_NAME,
    RECURRENCE_OUTPUTS_NAME,
};

const SMALL_HEADS: GatedDeltaHeads = GatedDeltaHeads {
    head_count: 2,
    key_dimension: 8,
    value_dimension: 4,
};

fn chunking(chunk_token_count: usize, chunk_count: usize) -> GatedDeltaChunking {
    GatedDeltaChunking::new(SMALL_HEADS, chunk_token_count, chunk_count).expect("valid")
}

#[test]
fn should_declare_the_six_inputs_and_two_outputs_in_the_state_layout() {
    let graph = chunked_gated_delta_graph(chunking(4, 3)).expect("the program builds");
    let (interface, _) = graph.finish().expect("a complete program");

    assert_eq!(interface.inputs().len(), 6);
    let keys = &interface.inputs()[interface.input_index(KEYS_NAME).expect("keys")];
    assert_eq!(keys.dimensions(), [1, 16, 1, 12]);
    let initial_state =
        &interface.inputs()[interface.input_index(INITIAL_STATE_NAME).expect("state")];
    assert_eq!(initial_state.dimensions(), [1, 8, 1, 8]);
    let outputs = &interface.outputs()[interface
        .output_index(RECURRENCE_OUTPUTS_NAME)
        .expect("outputs")];
    assert_eq!(outputs.dimensions(), [1, 8, 1, 12]);
    let final_state = &interface.outputs()[interface
        .output_index(FINAL_STATE_NAME)
        .expect("final state")];
    assert_eq!(final_state.dimensions(), initial_state.dimensions());
}

#[test]
fn should_build_a_single_one_token_chunk_without_doubling_or_stacking() {
    let graph = chunked_gated_delta_graph(chunking(1, 1)).expect("the program builds");

    assert!(graph.finish().is_ok());
}

fn operation_count(chunk_count: usize) -> usize {
    chunked_gated_delta_graph(chunking(4, chunk_count))
        .expect("the program builds")
        .operation_count()
}

#[test]
fn should_unroll_one_fixed_set_of_operations_for_each_added_chunk() {
    let per_chunk_from_two = operation_count(3) - operation_count(2);
    let per_chunk_from_three = operation_count(4) - operation_count(3);

    assert_eq!(per_chunk_from_two, per_chunk_from_three);
    assert!(per_chunk_from_two > 0);
}
