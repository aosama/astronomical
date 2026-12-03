use super::{
    ACTIVATIONS_FEATURE_NAME, PROJECTED_FEATURE_NAME, graph_model_description, model_description,
};
use crate::graph_interface::{GraphFeature, GraphInterface};
use crate::program_shape::ProgramShape;

fn contains_subsequence(encoded: &[u8], expected_bytes: &[u8]) -> bool {
    for window in encoded.windows(expected_bytes.len()) {
        if window == expected_bytes {
            return true;
        }
    }
    false
}

#[test]
fn should_declare_both_features_by_the_names_the_bridge_binds() {
    let description = model_description(ProgramShape::new(2, 3, 4).expect("valid shape"));

    assert!(contains_subsequence(
        &description,
        ACTIVATIONS_FEATURE_NAME.as_bytes()
    ));
    assert!(contains_subsequence(
        &description,
        PROJECTED_FEATURE_NAME.as_bytes()
    ));
}

#[test]
fn should_shape_the_input_by_input_channels_and_the_output_by_output_channels() {
    let description = model_description(ProgramShape::new(5, 3, 7).expect("valid shape"));

    // ArrayFeatureType shape [1, C, 1, T] then dataType FLOAT16 (65552).
    let input_array_type = [
        0x08, 0x01, 0x08, 0x05, 0x08, 0x01, 0x08, 0x07, 0x10, 0x90, 0x80, 0x04,
    ];
    let output_array_type = [
        0x08, 0x01, 0x08, 0x03, 0x08, 0x01, 0x08, 0x07, 0x10, 0x90, 0x80, 0x04,
    ];
    assert!(contains_subsequence(&description, &input_array_type));
    assert!(contains_subsequence(&description, &output_array_type));
}

#[test]
fn should_describe_a_single_token_single_channel_projection() {
    let description = model_description(ProgramShape::new(1, 1, 1).expect("valid shape"));

    assert!(contains_subsequence(
        &description,
        &[
            0x08, 0x01, 0x08, 0x01, 0x08, 0x01, 0x08, 0x01, 0x10, 0x90, 0x80, 0x04
        ]
    ));
}

fn index_of(encoded: &[u8], expected_text: &str) -> Option<usize> {
    for (window_index, window) in encoded.windows(expected_text.len()).enumerate() {
        if window == expected_text.as_bytes() {
            return Some(window_index);
        }
    }
    None
}

#[test]
fn should_describe_every_graph_feature_in_interface_order() {
    let interface = GraphInterface::new(
        vec![
            GraphFeature::new("hidden_states", 2048, 64).expect("valid"),
            GraphFeature::new("recurrent_state", 2048, 128).expect("valid"),
        ],
        vec![GraphFeature::new("next_hidden_states", 2048, 64).expect("valid")],
    )
    .expect("a valid interface");

    let description = graph_model_description(&interface);

    let hidden_position = index_of(&description, "hidden_states").expect("first input named");
    let state_position = index_of(&description, "recurrent_state").expect("second input named");
    let output_position = index_of(&description, "next_hidden_states").expect("output named");
    assert!(hidden_position < state_position && state_position < output_position);
    // 2048 as a varint is 0x80 0x10; 128 is 0x80 0x01.
    assert!(contains_subsequence(&description, &[0x08, 0x80, 0x10]));
    assert!(contains_subsequence(&description, &[0x08, 0x80, 0x01]));
}
