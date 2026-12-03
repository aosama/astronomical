use std::path::Path;

use test_harness::{PlatformRequirement, skip_without};

use super::run_stacked_layers;
use crate::decoder_run::layer_program_run::{RotaryPositions, run_layer_program};
use crate::decoder_run::layer_run_state::LayerRunState;
use crate::decoder_run::tiny_layer_programs::{
    assert_same_column, loaded_on_the_cpu, residual_stream, token_block,
};
use crate::documents::decoder_layer::deltanet_layer::{LayerStageOutputs, deltanet_layer_graph};
use crate::documents::decoder_layer::stacked_decoder::{
    StackedDecoderLayer, StackedDeltaNetLayer, stacked_decoder_graph,
};
use crate::documents::decoder_layer::test_layer_weights::{
    TINY_MIXER_SHAPE, TinyLayer, tiny_layer_shape,
};

const ROTARY: RotaryPositions = RotaryPositions { base: 100.0 };
const TOKEN_COUNT: usize = 2;

fn changed_layer() -> TinyLayer {
    let mut tiny_layer = TinyLayer::new();
    tiny_layer.convolution_weight.fill(0.25);
    tiny_layer
}

fn stacked_program(
    directory: &Path,
    first: &TinyLayer,
    second: &TinyLayer,
) -> crate::core_ml::CoreMlGraphProgram {
    let layers = [
        StackedDecoderLayer::DeltaNet(StackedDeltaNetLayer {
            mixer_shape: TINY_MIXER_SHAPE,
            weights: first.weights(),
            stage_outputs: LayerStageOutputs::LayerOnly,
            publish_recurrence_output: true,
        }),
        StackedDecoderLayer::DeltaNet(StackedDeltaNetLayer {
            mixer_shape: TINY_MIXER_SHAPE,
            weights: second.weights(),
            stage_outputs: LayerStageOutputs::LayerOnly,
            publish_recurrence_output: true,
        }),
    ];
    let graph =
        stacked_decoder_graph(tiny_layer_shape(TOKEN_COUNT), &layers).expect("the stack builds");
    loaded_on_the_cpu(graph, directory, "stacked_two")
}

fn one_layer_program(
    directory: &Path,
    tiny_layer: &TinyLayer,
    stem: &str,
) -> crate::core_ml::CoreMlGraphProgram {
    let graph = deltanet_layer_graph(
        tiny_layer_shape(TOKEN_COUNT),
        TINY_MIXER_SHAPE,
        &tiny_layer.weights(),
        LayerStageOutputs::LayerOnly,
    )
    .expect("the layer builds");
    loaded_on_the_cpu(graph, directory, stem)
}

#[test]
fn should_match_two_separate_layers_when_they_share_one_program() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_match_two_separate_layers_when_they_share_one_program",
    ) {
        return;
    }
    let directory = tempfile::tempdir().expect("a scratch directory");
    let first = TinyLayer::new();
    let second = changed_layer();
    let mut first_program = one_layer_program(directory.path(), &first, "first_layer");
    let mut second_program = one_layer_program(directory.path(), &second, "second_layer");
    let mut stacked = stacked_program(directory.path(), &first, &second);
    let hidden = token_block(&residual_stream(TOKEN_COUNT), TOKEN_COUNT, 0, TOKEN_COUNT);

    let mut separate_states = [
        LayerRunState::empty_deltanet(TINY_MIXER_SHAPE),
        LayerRunState::empty_deltanet(TINY_MIXER_SHAPE),
    ];
    let after_first =
        run_layer_program(&mut first_program, &mut separate_states[0], &hidden, ROTARY)
            .expect("the first layer");
    let separate_output = run_layer_program(
        &mut second_program,
        &mut separate_states[1],
        &after_first,
        ROTARY,
    )
    .expect("the second layer");

    let mut stacked_states = [
        LayerRunState::empty_deltanet(TINY_MIXER_SHAPE),
        LayerRunState::empty_deltanet(TINY_MIXER_SHAPE),
    ];
    let stacked_output =
        run_stacked_layers(&mut stacked, &mut stacked_states, &hidden, ROTARY).expect("the stack");

    assert_same_column(
        &crate::weights::half_precision::f16_bits_slice_to_f32(&separate_output),
        &crate::weights::half_precision::f16_bits_slice_to_f32(&stacked_output),
    );
    assert_same_carry(&separate_states[0], &stacked_states[0]);
    assert_same_carry(&separate_states[1], &stacked_states[1]);

    let mut one_state = [LayerRunState::empty_deltanet(TINY_MIXER_SHAPE)];
    let refused = run_stacked_layers(&mut stacked, &mut one_state, &hidden, ROTARY);
    assert!(matches!(
        refused,
        Err(
            crate::decoder_run::run_error::DecoderRunError::LayerCountMismatch {
                layer_count: 2,
                state_count: 1,
            }
        )
    ));
}

fn assert_same_carry(separate: &LayerRunState, stacked: &LayerRunState) {
    let LayerRunState::DeltaNet(separate_carry) = separate else {
        panic!("a DeltaNet state");
    };
    let LayerRunState::DeltaNet(stacked_carry) = stacked else {
        panic!("a DeltaNet state");
    };
    assert_eq!(
        separate_carry.convolution_window,
        stacked_carry.convolution_window
    );
    assert_eq!(
        separate_carry.recurrent_state,
        stacked_carry.recurrent_state
    );
}
