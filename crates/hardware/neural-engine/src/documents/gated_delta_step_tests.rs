use super::single_token_gated_delta_graph;
use crate::documents::gated_delta_layout::{
    FINAL_STATE_NAME, GatedDeltaHeads, INITIAL_STATE_NAME, RECURRENCE_OUTPUTS_NAME,
};

#[test]
fn should_read_and_write_the_state_in_the_chunked_programs_layout() {
    let heads = GatedDeltaHeads {
        head_count: 16,
        key_dimension: 128,
        value_dimension: 128,
    };

    let (interface, _) = single_token_gated_delta_graph(heads)
        .expect("the program builds")
        .finish()
        .expect("a complete program");

    let initial_state =
        &interface.inputs()[interface.input_index(INITIAL_STATE_NAME).expect("state")];
    let final_state = &interface.outputs()[interface
        .output_index(FINAL_STATE_NAME)
        .expect("final state")];
    assert_eq!(initial_state.dimensions(), [1, 2048, 1, 128]);
    assert_eq!(final_state.dimensions(), initial_state.dimensions());
    let outputs = &interface.outputs()[interface
        .output_index(RECURRENCE_OUTPUTS_NAME)
        .expect("outputs")];
    assert_eq!(outputs.dimensions(), [1, 2048, 1, 1]);
}

#[test]
fn should_build_for_a_single_one_dimensional_head() {
    let heads = GatedDeltaHeads {
        head_count: 1,
        key_dimension: 1,
        value_dimension: 1,
    };

    assert!(single_token_gated_delta_graph(heads).is_ok());
}

#[test]
fn should_refuse_heads_with_no_channels() {
    let heads = GatedDeltaHeads {
        head_count: 0,
        key_dimension: 128,
        value_dimension: 128,
    };

    assert!(single_token_gated_delta_graph(heads).is_err());
}
