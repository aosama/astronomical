use super::{
    CONTEXT_KEYS_NAME, CONTEXT_MASK_NAME, CONTEXT_VALUES_NAME, NEW_KEYS_NAME, NEW_VALUES_NAME,
    ROTARY_COSINES_NAME, ROTARY_SINES_NAME, attention_layer_graph,
};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::decoder_layer::layer_interface::{HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME};
use crate::documents::decoder_layer::test_layer_weights::{
    HIDDEN, TinyAttentionLayer, tiny_attention_shape, tiny_layer_shape,
};
use crate::graph_interface::GraphInterface;

fn input_dimensions(interface: &GraphInterface, name: &str) -> Option<Vec<usize>> {
    for feature in interface.inputs() {
        if feature.name() == name {
            return Some(feature.dimensions().to_vec());
        }
    }
    None
}

fn output_dimensions(interface: &GraphInterface, name: &str) -> Option<Vec<usize>> {
    for feature in interface.outputs() {
        if feature.name() == name {
            return Some(feature.dimensions().to_vec());
        }
    }
    None
}

#[test]
fn should_start_a_prompt_with_no_context_inputs() {
    let tiny_layer = TinyAttentionLayer::new();

    let (interface, _) = attention_layer_graph(
        tiny_layer_shape(4),
        tiny_attention_shape(0),
        &tiny_layer.weights(),
    )
    .expect("the layer builds")
    .finish()
    .expect("a complete program");

    assert_eq!(
        input_dimensions(&interface, HIDDEN_STATES_NAME),
        Some(vec![1, HIDDEN, 1, 4])
    );
    // One rotary pair a head, one column a token.
    assert_eq!(
        input_dimensions(&interface, ROTARY_COSINES_NAME),
        Some(vec![1, 1, 1, 4])
    );
    assert_eq!(
        input_dimensions(&interface, ROTARY_SINES_NAME),
        Some(vec![1, 1, 1, 4])
    );
    assert_eq!(input_dimensions(&interface, CONTEXT_KEYS_NAME), None);
    assert_eq!(input_dimensions(&interface, CONTEXT_MASK_NAME), None);
    assert_eq!(
        output_dimensions(&interface, LAYER_OUTPUTS_NAME),
        Some(vec![1, HIDDEN, 1, 4])
    );
    assert_eq!(
        output_dimensions(&interface, NEW_KEYS_NAME),
        Some(vec![1, 4, 1, 4])
    );
    assert_eq!(
        output_dimensions(&interface, NEW_VALUES_NAME),
        Some(vec![1, 4, 1, 4])
    );
}

#[test]
fn should_read_one_reply_token_over_fixed_context_slots() {
    let tiny_layer = TinyAttentionLayer::new();

    let (interface, _) = attention_layer_graph(
        tiny_layer_shape(1),
        tiny_attention_shape(6),
        &tiny_layer.weights(),
    )
    .expect("the layer builds")
    .finish()
    .expect("a complete program");

    assert_eq!(
        input_dimensions(&interface, CONTEXT_KEYS_NAME),
        Some(vec![1, 4, 1, 6])
    );
    assert_eq!(
        input_dimensions(&interface, CONTEXT_VALUES_NAME),
        Some(vec![1, 4, 1, 6])
    );
    assert_eq!(
        input_dimensions(&interface, CONTEXT_MASK_NAME),
        Some(vec![1, 6, 1, 1])
    );
    assert_eq!(
        output_dimensions(&interface, LAYER_OUTPUTS_NAME),
        Some(vec![1, HIDDEN, 1, 1])
    );
    assert_eq!(
        output_dimensions(&interface, NEW_KEYS_NAME),
        Some(vec![1, 4, 1, 1])
    );
}

#[test]
fn should_refuse_an_input_norm_gain_of_the_wrong_length() {
    let tiny_layer = TinyAttentionLayer::new();
    let mut weights = tiny_layer.weights();
    weights.input_norm_gain = &tiny_layer.unit_gains[..HIDDEN - 1];

    let refused = attention_layer_graph(tiny_layer_shape(2), tiny_attention_shape(0), &weights);

    assert!(matches!(
        refused,
        Err(DecoderLayerError::WeightLength { .. })
    ));
}
