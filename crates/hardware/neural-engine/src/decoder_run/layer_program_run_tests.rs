//! The runner over tiny layers compiled by the real Core ML on the CPU: a
//! layer read in several runs must end where one run over the same tokens
//! does, which is what carrying its state between programs has to preserve.

use test_harness::{PlatformRequirement, skip_without};

use super::run_layer_program;
use crate::decoder_run::layer_run_state::LayerRunState;
use crate::decoder_run::run_error::DecoderRunError;
use crate::decoder_run::tiny_layer_programs::{
    ROTARY, assert_same_column, attention_program, deltanet_program, last_token_column,
    residual_stream, token_block,
};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::decoder_layer::test_layer_weights::{TINY_MIXER_SHAPE, tiny_attention_shape};

#[test]
fn should_end_a_deltanet_layer_read_in_three_runs_where_one_run_ends() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_end_a_deltanet_layer_read_in_three_runs_where_one_run_ends",
    ) {
        return;
    }
    let directory = tempfile::tempdir().expect("a scratch directory");
    let stream_values = residual_stream(4);
    let mut whole_program = deltanet_program(directory.path(), 4);
    let mut block_program = deltanet_program(directory.path(), 2);
    let mut token_program = deltanet_program(directory.path(), 1);

    let mut whole_state = LayerRunState::empty_deltanet(TINY_MIXER_SHAPE);
    let whole_outputs = run_layer_program(
        &mut whole_program,
        &mut whole_state,
        &token_block(&stream_values, 4, 0, 4),
        ROTARY,
    )
    .expect("the whole run");
    let mut split_state = LayerRunState::empty_deltanet(TINY_MIXER_SHAPE);
    run_layer_program(
        &mut block_program,
        &mut split_state,
        &token_block(&stream_values, 4, 0, 2),
        ROTARY,
    )
    .expect("the first two tokens");
    let mut last_outputs = Vec::new();
    for token_index in 2..4 {
        last_outputs = run_layer_program(
            &mut token_program,
            &mut split_state,
            &token_block(&stream_values, 4, token_index, 1),
            ROTARY,
        )
        .expect("one token");
    }

    assert_same_column(
        &last_token_column(&whole_outputs, 4),
        &last_token_column(&last_outputs, 1),
    );
}

#[test]
fn should_end_an_attention_layer_read_over_context_slots_where_one_run_ends() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_end_an_attention_layer_read_over_context_slots_where_one_run_ends",
    ) {
        return;
    }
    let (token_count, slot_count) = (5, 6);
    let directory = tempfile::tempdir().expect("a scratch directory");
    let stream_values = residual_stream(token_count);
    let mut whole_program = attention_program(directory.path(), token_count, 0);
    let mut block_program = attention_program(directory.path(), 2, slot_count);
    let mut token_program = attention_program(directory.path(), 1, slot_count);

    // A program with no context inputs still hands its keys and values on,
    // so its layer keeps slots for them.
    let mut whole_state = LayerRunState::empty_attention(tiny_attention_shape(token_count));
    let whole_outputs = run_layer_program(
        &mut whole_program,
        &mut whole_state,
        &token_block(&stream_values, token_count, 0, token_count),
        ROTARY,
    )
    .expect("the whole run");
    // Two blocks of two tokens, the second over the first's keys and values,
    // then the fifth token alone at position 4.
    let mut split_state = LayerRunState::empty_attention(tiny_attention_shape(slot_count));
    for first_token in [0, 2] {
        run_layer_program(
            &mut block_program,
            &mut split_state,
            &token_block(&stream_values, token_count, first_token, 2),
            ROTARY,
        )
        .expect("a block of two tokens");
    }
    let last_outputs = run_layer_program(
        &mut token_program,
        &mut split_state,
        &token_block(&stream_values, token_count, 4, 1),
        ROTARY,
    )
    .expect("the fifth token");

    assert_same_column(
        &last_token_column(&whole_outputs, token_count),
        &last_token_column(&last_outputs, 1),
    );
    let LayerRunState::Attention(context) = split_state else {
        panic!("an attention state");
    };
    assert_eq!(context.held_token_count(), token_count);
}

#[test]
fn should_refuse_a_deltanet_program_handed_an_attention_layers_state() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_refuse_a_deltanet_program_handed_an_attention_layers_state",
    ) {
        return;
    }
    let directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = deltanet_program(directory.path(), 2);
    let mut state = LayerRunState::empty_attention(tiny_attention_shape(4));

    let refused = run_layer_program(
        &mut program,
        &mut state,
        &token_block(&residual_stream(2), 2, 0, 2),
        ROTARY,
    );

    assert!(matches!(
        refused,
        Err(DecoderRunError::StateOfAnotherLayerKind {
            program_kind: "Gated DeltaNet",
            state_kind: "full-attention",
        })
    ));
}

#[test]
fn should_refuse_context_slots_of_another_size_than_the_programs() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_refuse_context_slots_of_another_size_than_the_programs",
    ) {
        return;
    }
    let directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = attention_program(directory.path(), 1, 6);
    let mut state = LayerRunState::empty_attention(tiny_attention_shape(4));

    let refused = run_layer_program(
        &mut program,
        &mut state,
        &token_block(&residual_stream(1), 1, 0, 1),
        ROTARY,
    );

    assert!(matches!(
        refused,
        Err(DecoderRunError::ContextSlotCountMismatch {
            program_slot_count: 6,
            state_slot_count: 4,
        })
    ));
}

#[test]
fn should_refuse_a_full_context_before_it_overflows() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_refuse_a_full_context_before_it_overflows",
    ) {
        return;
    }
    let directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = attention_program(directory.path(), 1, 1);
    let mut state = LayerRunState::empty_attention(tiny_attention_shape(1));
    let one_token = token_block(&residual_stream(1), 1, 0, 1);
    run_layer_program(&mut program, &mut state, &one_token, ROTARY).expect("the slot's one token");

    let refused = run_layer_program(&mut program, &mut state, &one_token, ROTARY);

    assert!(matches!(
        refused,
        Err(DecoderRunError::Layer(
            DecoderLayerError::ContextSlotsFull { .. }
        ))
    ));
    let LayerRunState::Attention(context) = &state else {
        panic!("the state stays an attention layer's");
    };
    assert_eq!(context.held_token_count(), 1);
}

#[test]
fn should_refuse_an_attention_program_handed_a_deltanet_layers_state() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_refuse_an_attention_program_handed_a_deltanet_layers_state",
    ) {
        return;
    }
    let directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = attention_program(directory.path(), 2, 4);
    let mut state = LayerRunState::empty_deltanet(TINY_MIXER_SHAPE);

    let refused = run_layer_program(
        &mut program,
        &mut state,
        &token_block(&residual_stream(2), 2, 0, 2),
        ROTARY,
    );

    assert!(matches!(
        refused,
        Err(DecoderRunError::StateOfAnotherLayerKind {
            program_kind: "full-attention",
            state_kind: "Gated DeltaNet",
        })
    ));
}
