use super::{
    StackedAttentionLayer, StackedDecoderLayer, StackedDeltaNetLayer, stacked_decoder_graph,
};
use crate::documents::decoder_layer::deltanet_layer::{
    CONVOLUTION_WINDOW_NAME, LayerStageOutputs, NEXT_CONVOLUTION_WINDOW_NAME, RECURRENCE_STAGE_NAME,
};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::decoder_layer::layer_interface::{HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME};
use crate::documents::decoder_layer::test_layer_weights::{
    HIDDEN, TINY_MIXER_SHAPE, TinyAttentionLayer, TinyLayer, tiny_attention_shape, tiny_layer_shape,
};
use crate::documents::gated_delta_layout::{FINAL_STATE_NAME, INITIAL_STATE_NAME};
use crate::graph_interface::GraphInterface;

fn feature_is_present(interface: &GraphInterface, name: &str, is_input: bool) -> bool {
    let features = if is_input {
        interface.inputs()
    } else {
        interface.outputs()
    };
    features.iter().any(|feature| feature.name() == name)
}

fn indexed(stem: &str, layer_index: usize) -> String {
    format!("{stem}_{layer_index}")
}

fn deltanet_layer<'weights>(
    tiny_layer: &'weights TinyLayer,
    publish_recurrence_output: bool,
) -> StackedDecoderLayer<'weights> {
    StackedDecoderLayer::DeltaNet(StackedDeltaNetLayer {
        mixer_shape: TINY_MIXER_SHAPE,
        weights: tiny_layer.weights(),
        stage_outputs: LayerStageOutputs::LayerOnly,
        publish_recurrence_output,
    })
}

#[test]
fn should_refuse_a_stack_with_no_layers() {
    let refused = stacked_decoder_graph(tiny_layer_shape(2), &[]);

    assert!(matches!(refused, Err(DecoderLayerError::EmptyDecoderStack)));
}

#[test]
fn should_keep_one_residual_stream_across_two_deltanet_layers() {
    let first_layer = TinyLayer::new();
    let second_layer = TinyLayer::new();
    let layers = [
        deltanet_layer(&first_layer, true),
        deltanet_layer(&second_layer, true),
    ];
    let (interface, _) = stacked_decoder_graph(tiny_layer_shape(2), &layers)
        .expect("the stack builds")
        .finish()
        .expect("a complete program");

    assert!(feature_is_present(&interface, HIDDEN_STATES_NAME, true));
    assert!(feature_is_present(&interface, LAYER_OUTPUTS_NAME, false));
    assert!(!feature_is_present(&interface, "layer_outputs_0", false));
    for layer_index in 0..2 {
        assert!(feature_is_present(
            &interface,
            &indexed(CONVOLUTION_WINDOW_NAME, layer_index),
            true
        ));
        assert!(feature_is_present(
            &interface,
            &indexed(INITIAL_STATE_NAME, layer_index),
            true
        ));
        assert!(feature_is_present(
            &interface,
            &indexed(NEXT_CONVOLUTION_WINDOW_NAME, layer_index),
            false
        ));
        assert!(feature_is_present(
            &interface,
            &indexed(FINAL_STATE_NAME, layer_index),
            false
        ));
        assert!(feature_is_present(
            &interface,
            &indexed(RECURRENCE_STAGE_NAME, layer_index),
            false
        ));
    }
    // One hidden input, two windows, two states.
    assert_eq!(interface.inputs().len(), 5);
    // One stream output, two windows, two states, two recurrence anchors.
    assert_eq!(interface.outputs().len(), 7);
    let hidden = interface
        .inputs()
        .iter()
        .find(|feature| feature.name() == HIDDEN_STATES_NAME)
        .expect("the residual input");
    assert_eq!(hidden.dimensions(), [1, HIDDEN, 1, 2]);
}

#[test]
fn should_omit_the_recurrence_output_when_asked() {
    let only_layer = TinyLayer::new();
    let layers = [deltanet_layer(&only_layer, false)];
    let (interface, _) = stacked_decoder_graph(tiny_layer_shape(2), &layers)
        .expect("the layer builds")
        .finish()
        .expect("a complete program");

    assert!(!feature_is_present(
        &interface,
        &indexed(RECURRENCE_STAGE_NAME, 0),
        false
    ));
    assert_eq!(interface.outputs().len(), 3);
}

#[test]
fn should_name_an_attention_layer_after_a_deltanet_layer() {
    let deltanet = TinyLayer::new();
    let attention = TinyAttentionLayer::new();
    let layers = [
        deltanet_layer(&deltanet, false),
        StackedDecoderLayer::Attention(StackedAttentionLayer {
            mixer_shape: tiny_attention_shape(3),
            weights: attention.weights(),
        }),
    ];
    let (interface, _) = stacked_decoder_graph(tiny_layer_shape(2), &layers)
        .expect("the stack builds")
        .finish()
        .expect("a complete program");

    assert!(feature_is_present(&interface, "context_keys_1", true));
    assert!(feature_is_present(&interface, "context_mask_1", true));
    assert!(feature_is_present(&interface, "new_keys_1", false));
    assert!(feature_is_present(&interface, "rotary_cosines_1", true));
    assert!(!feature_is_present(&interface, "context_keys_0", true));
}
