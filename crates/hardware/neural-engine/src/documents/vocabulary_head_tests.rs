use super::{
    FINAL_HIDDEN_STATES_NAME, MAXIMUM_SLICE_TOKEN_COUNT, VocabularyHeadWeights, logits_slice_name,
    vocabulary_head_graph,
};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::decoder_layer::test_layer_weights::{
    HIDDEN, ternary_tables, tiny_layer_shape,
};

const SIGNS: [f32; HIDDEN] = [1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0];

#[test]
fn should_return_one_output_a_lexicon_slice() {
    let lexicon_slices = [
        vec![ternary_tables(5, HIDDEN)],
        vec![ternary_tables(3, HIDDEN)],
    ];
    let weights = VocabularyHeadWeights {
        final_norm_gain: &[1.0; HIDDEN],
        hidden_signs: &SIGNS,
        lexicon_slices: &lexicon_slices,
    };

    let graph = vocabulary_head_graph(tiny_layer_shape(1), &weights).expect("the head builds");
    let (interface, _) = graph.finish().expect("a complete program");

    assert_eq!(interface.inputs().len(), 1);
    assert_eq!(interface.inputs()[0].name(), FINAL_HIDDEN_STATES_NAME);
    assert_eq!(interface.outputs().len(), 2);
    let first_slice = &interface.outputs()[interface
        .output_index(&logits_slice_name(0))
        .expect("the first slice")];
    assert_eq!(first_slice.dimensions(), [1, 5, 1, 1]);
    let second_slice = &interface.outputs()[interface
        .output_index(&logits_slice_name(1))
        .expect("the second slice")];
    assert_eq!(second_slice.dimensions(), [1, 3, 1, 1]);
}

#[test]
fn should_refuse_a_final_norm_gain_of_the_wrong_length() {
    let lexicon_slices = [vec![ternary_tables(5, HIDDEN)]];
    let weights = VocabularyHeadWeights {
        final_norm_gain: &[1.0; HIDDEN - 1],
        hidden_signs: &SIGNS,
        lexicon_slices: &lexicon_slices,
    };

    let refused = vocabulary_head_graph(tiny_layer_shape(1), &weights);

    assert!(matches!(
        refused,
        Err(DecoderLayerError::WeightLength {
            weight_name: "final norm gain",
            ..
        })
    ));
}

#[test]
fn should_refuse_a_slice_wider_than_one_neural_engine_axis() {
    let lexicon_slices = [vec![ternary_tables(MAXIMUM_SLICE_TOKEN_COUNT + 1, HIDDEN)]];
    let weights = VocabularyHeadWeights {
        final_norm_gain: &[1.0; HIDDEN],
        hidden_signs: &SIGNS,
        lexicon_slices: &lexicon_slices,
    };

    let refused = vocabulary_head_graph(tiny_layer_shape(1), &weights);

    assert!(matches!(
        refused,
        Err(DecoderLayerError::LexiconSliceTooWide { slice_index: 0, .. })
    ));
}

#[test]
fn should_refuse_a_slice_reading_another_width_than_the_hidden_state() {
    let lexicon_slices = [vec![ternary_tables(5, HIDDEN / 2)]];
    let weights = VocabularyHeadWeights {
        final_norm_gain: &[1.0; HIDDEN],
        hidden_signs: &SIGNS,
        lexicon_slices: &lexicon_slices,
    };

    assert!(vocabulary_head_graph(tiny_layer_shape(1), &weights).is_err());
}

#[test]
fn should_sum_multi_part_contraction_slices_across_hidden_channels() {
    let lexicon_slices = [vec![
        ternary_tables(5, HIDDEN / 2),
        ternary_tables(5, HIDDEN / 2),
    ]];
    let weights = VocabularyHeadWeights {
        final_norm_gain: &[1.0; HIDDEN],
        hidden_signs: &SIGNS,
        lexicon_slices: &lexicon_slices,
    };

    let graph = vocabulary_head_graph(tiny_layer_shape(1), &weights).expect("multi-part head");
    let (interface, _) = graph.finish().expect("complete program");
    assert_eq!(interface.outputs().len(), 1);
    assert_eq!(interface.outputs()[0].dimensions(), [1, 5, 1, 1]);
}

#[test]
fn should_take_a_slice_exactly_as_wide_as_one_neural_engine_axis() {
    let lexicon_slices = [vec![ternary_tables(MAXIMUM_SLICE_TOKEN_COUNT, HIDDEN)]];
    let weights = VocabularyHeadWeights {
        final_norm_gain: &[1.0; HIDDEN],
        hidden_signs: &SIGNS,
        lexicon_slices: &lexicon_slices,
    };

    let graph = vocabulary_head_graph(tiny_layer_shape(1), &weights).expect("the head builds");
    let (interface, _) = graph.finish().expect("a complete program");

    assert_eq!(
        interface.outputs()[0].dimensions(),
        [1, MAXIMUM_SLICE_TOKEN_COUNT, 1, 1]
    );
}

#[test]
fn should_refuse_rotation_signs_of_another_length_than_the_hidden_state() {
    let lexicon_slices = [vec![ternary_tables(5, HIDDEN)]];
    let weights = VocabularyHeadWeights {
        final_norm_gain: &[1.0; HIDDEN],
        hidden_signs: &SIGNS[..HIDDEN - 1],
        lexicon_slices: &lexicon_slices,
    };

    assert!(vocabulary_head_graph(tiny_layer_shape(1), &weights).is_err());
}

#[test]
fn should_refuse_a_head_with_no_lexicon_slices() {
    let weights = VocabularyHeadWeights {
        final_norm_gain: &[1.0; HIDDEN],
        hidden_signs: &SIGNS,
        lexicon_slices: &[],
    };

    assert!(matches!(
        vocabulary_head_graph(tiny_layer_shape(1), &weights),
        Err(DecoderLayerError::NoLexiconSlices)
    ));
}
