use super::{
    CONVOLUTION_WINDOW_NAME, HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME, LayerStageOutputs,
    NEXT_CONVOLUTION_WINDOW_NAME, RECURRENCE_STAGE_NAME, deltanet_layer_graph,
};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::decoder_layer::test_layer_weights::{
    HIDDEN, TINY_MIXER_SHAPE, TinyLayer, tiny_layer_shape,
};
use crate::documents::gated_delta_layout::{FINAL_STATE_NAME, INITIAL_STATE_NAME};
use crate::graph_interface::GraphInterface;

fn feature_dimensions(interface: &GraphInterface, name: &str, is_input: bool) -> Vec<usize> {
    let features = if is_input {
        interface.inputs()
    } else {
        interface.outputs()
    };
    for feature in features {
        if feature.name() == name {
            return feature.dimensions().to_vec();
        }
    }
    panic!("the program has no feature {name}");
}

#[test]
fn should_take_the_stream_and_carry_and_return_both_for_a_prompt() {
    let tiny_layer = TinyLayer::new();

    let (interface, _) = deltanet_layer_graph(
        tiny_layer_shape(4),
        TINY_MIXER_SHAPE,
        &tiny_layer.weights(),
        LayerStageOutputs::LayerOnly,
    )
    .expect("the layer builds")
    .finish()
    .expect("a complete program");

    assert_eq!(
        feature_dimensions(&interface, HIDDEN_STATES_NAME, true),
        [1, HIDDEN, 1, 4]
    );
    // q, k and v of one head of 4, behind a kernel of 2: one earlier token.
    assert_eq!(
        feature_dimensions(&interface, CONVOLUTION_WINDOW_NAME, true),
        [1, 12, 1, 1]
    );
    assert_eq!(
        feature_dimensions(&interface, INITIAL_STATE_NAME, true),
        [1, 4, 1, 4]
    );
    assert_eq!(
        feature_dimensions(&interface, LAYER_OUTPUTS_NAME, false),
        [1, HIDDEN, 1, 4]
    );
    assert_eq!(
        feature_dimensions(&interface, NEXT_CONVOLUTION_WINDOW_NAME, false),
        [1, 12, 1, 1]
    );
    assert_eq!(
        feature_dimensions(&interface, FINAL_STATE_NAME, false),
        [1, 4, 1, 4]
    );
    // The recurrence's own output is the fourth: it keeps the program on the
    // Neural Engine.
    assert_eq!(
        feature_dimensions(&interface, RECURRENCE_STAGE_NAME, false),
        [1, 4, 1, 4]
    );
    assert_eq!(interface.outputs().len(), 4);
}

#[test]
fn should_build_the_one_token_step_for_a_reply() {
    let tiny_layer = TinyLayer::new();

    let (interface, _) = deltanet_layer_graph(
        tiny_layer_shape(1),
        TINY_MIXER_SHAPE,
        &tiny_layer.weights(),
        LayerStageOutputs::LayerOnly,
    )
    .expect("a one-token layer builds")
    .finish()
    .expect("a complete program");

    assert_eq!(
        feature_dimensions(&interface, LAYER_OUTPUTS_NAME, false),
        [1, HIDDEN, 1, 1]
    );
}

#[test]
fn should_add_every_stage_only_when_asked() {
    let tiny_layer = TinyLayer::new();

    let (interface, _) = deltanet_layer_graph(
        tiny_layer_shape(2),
        TINY_MIXER_SHAPE,
        &tiny_layer.weights(),
        LayerStageOutputs::EveryStage,
    )
    .expect("the layer builds")
    .finish()
    .expect("a complete program");

    assert_eq!(
        feature_dimensions(&interface, RECURRENCE_STAGE_NAME, false),
        [1, 4, 1, 2]
    );
    assert_eq!(interface.outputs().len(), 12);
}

#[test]
fn should_refuse_a_prompt_that_is_not_whole_chunks() {
    let tiny_layer = TinyLayer::new();

    let refused = deltanet_layer_graph(
        tiny_layer_shape(3),
        TINY_MIXER_SHAPE,
        &tiny_layer.weights(),
        LayerStageOutputs::LayerOnly,
    );

    assert!(matches!(
        refused,
        Err(DecoderLayerError::TokensNotWholeChunks {
            token_count: 3,
            chunk_token_count: 2
        })
    ));
}

#[test]
fn should_refuse_a_convolution_weight_of_the_wrong_length() {
    let mut tiny_layer = TinyLayer::new();
    tiny_layer.convolution_weight.pop();

    let refused = deltanet_layer_graph(
        tiny_layer_shape(2),
        TINY_MIXER_SHAPE,
        &tiny_layer.weights(),
        LayerStageOutputs::LayerOnly,
    );

    assert!(matches!(
        refused,
        Err(DecoderLayerError::WeightLength {
            weight_name: "convolution",
            expected: 24,
            actual: 23
        })
    ));
}
