//! A stack of one tiny Gated DeltaNet layer and one tiny full-attention layer
//! on Core ML's CPU: a prompt read as a block and then token by token must
//! end where the same prompt read as two blocks ends.

use std::path::Path;

use test_harness::{PlatformRequirement, skip_without};

use super::{DecoderStack, LayerPrograms, last_token_column};
use crate::decoder_run::layer_run_state::LayerRunState;
use crate::decoder_run::run_error::DecoderRunError;
use crate::decoder_run::tiny_layer_programs::{
    ROTARY, assert_same_column, attention_program, deltanet_program, residual_stream, token_block,
};
use crate::documents::decoder_layer::test_layer_weights::{TINY_MIXER_SHAPE, tiny_attention_shape};
use crate::weights::half_precision::f16_bits_slice_to_f32;

const BLOCK_TOKEN_COUNT: usize = 2;
const SLOT_COUNT: usize = 6;

fn empty_states() -> Vec<LayerRunState> {
    vec![
        LayerRunState::empty_deltanet(TINY_MIXER_SHAPE),
        LayerRunState::empty_attention(tiny_attention_shape(SLOT_COUNT)),
    ]
}

fn tiny_stack(directory: &Path) -> DecoderStack {
    let mut states = empty_states();
    let attention_state = states.pop().expect("the attention state");
    let deltanet_state = states.pop().expect("the DeltaNet state");
    DecoderStack::new(
        vec![
            LayerPrograms {
                prompt: deltanet_program(directory, BLOCK_TOKEN_COUNT),
                reply: deltanet_program(directory, 1),
                state: deltanet_state,
            },
            LayerPrograms {
                prompt: attention_program(directory, BLOCK_TOKEN_COUNT, SLOT_COUNT),
                reply: attention_program(directory, 1, SLOT_COUNT),
                state: attention_state,
            },
        ],
        ROTARY,
    )
}

#[test]
fn should_end_a_prompt_read_token_by_token_where_blocks_end() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_end_a_prompt_read_token_by_token_where_blocks_end",
    ) {
        return;
    }
    let directory = tempfile::tempdir().expect("a scratch directory");
    let stream_values = residual_stream(4);
    let mut stack = tiny_stack(directory.path());

    stack
        .read_prompt_block(&token_block(&stream_values, 4, 0, 2))
        .expect("the first block");
    let block_outputs = stack
        .read_prompt_block(&token_block(&stream_values, 4, 2, 2))
        .expect("the second block");
    stack.restart(empty_states()).expect("the stack restarts");
    stack
        .read_prompt_block(&token_block(&stream_values, 4, 0, 2))
        .expect("the first block again");
    stack
        .read_token(&token_block(&stream_values, 4, 2, 1))
        .expect("the third token");
    let token_outputs = stack
        .read_token(&token_block(&stream_values, 4, 3, 1))
        .expect("the fourth token");

    assert_eq!(stack.layer_count(), 2);
    assert_same_column(
        &f16_bits_slice_to_f32(&last_token_column(&block_outputs, 2)),
        &f16_bits_slice_to_f32(&token_outputs),
    );
}

#[test]
fn should_keep_every_layers_output_and_end_where_the_plain_read_ends() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_keep_every_layers_output_and_end_where_the_plain_read_ends",
    ) {
        return;
    }
    let directory = tempfile::tempdir().expect("a scratch directory");
    let block = token_block(&residual_stream(2), 2, 0, 2);
    let mut stack = tiny_stack(directory.path());

    let plain_outputs = stack.read_prompt_block(&block).expect("the plain read");
    stack.restart(empty_states()).expect("the stack restarts");
    let every_layer = stack
        .read_prompt_block_keeping_every_layer(&block)
        .expect("the kept read");

    assert_eq!(every_layer.len(), 2);
    assert_eq!(every_layer[1], plain_outputs);
    assert_ne!(every_layer[0], every_layer[1]);
}

#[test]
fn should_refuse_a_read_past_the_context_before_any_layer_runs() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_refuse_a_read_past_the_context_before_any_layer_runs",
    ) {
        return;
    }
    let directory = tempfile::tempdir().expect("a scratch directory");
    let stream_values = residual_stream(SLOT_COUNT);
    let mut stack = tiny_stack(directory.path());
    for first_token in [0, 2] {
        stack
            .read_prompt_block(&token_block(&stream_values, SLOT_COUNT, first_token, 2))
            .expect("a block the slots hold");
    }
    let one_token = token_block(&stream_values, SLOT_COUNT, 4, 1);
    stack.read_token(&one_token).expect("the fifth token");

    // Five of six slots are held: a block of two does not fit, one token does.
    let refused_block = stack.read_prompt_block(&token_block(&stream_values, SLOT_COUNT, 4, 2));
    assert!(matches!(
        refused_block,
        Err(DecoderRunError::ContextFull {
            held_token_count: 5,
            read_token_count: 2,
            slot_count: SLOT_COUNT,
        })
    ));
    let last_outputs = stack
        .read_token(&one_token)
        .expect("the token that fills the slots");
    assert_eq!(last_outputs.len(), one_token.len());
    assert!(matches!(
        stack.read_token(&one_token),
        Err(DecoderRunError::ContextFull {
            held_token_count: SLOT_COUNT,
            read_token_count: 1,
            slot_count: SLOT_COUNT,
        })
    ));
}

#[test]
fn should_refuse_to_restart_with_states_for_another_number_of_layers() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_refuse_to_restart_with_states_for_another_number_of_layers",
    ) {
        return;
    }
    let directory = tempfile::tempdir().expect("a scratch directory");
    let mut stack = tiny_stack(directory.path());

    let refused = stack.restart(vec![LayerRunState::empty_deltanet(TINY_MIXER_SHAPE)]);

    assert!(matches!(
        refused,
        Err(DecoderRunError::LayerCountMismatch {
            layer_count: 2,
            state_count: 1,
        })
    ));
}

#[test]
fn should_take_the_last_tokens_column_of_a_block() {
    // Two channels of three tokens.
    assert_eq!(last_token_column(&[1, 2, 3, 4, 5, 6], 3), vec![3, 6]);
    assert_eq!(last_token_column(&[7, 8], 1), vec![7, 8]);
}

#[test]
fn should_return_no_column_for_no_tokens() {
    assert!(last_token_column(&[], 0).is_empty());
}
