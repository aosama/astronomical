use model_primitives::synthetic_weights_test_support::initialize_test_runtime as test_runtime;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use super::KeptDraftedRows;
use crate::growing_sequence::GrowingSequence;
use crate::request_state::{IndexerLayerState, Qwen4ExpRequestState};

const WINDOW_LENGTH: i32 = 9;
const COMPRESS_RATIO: i32 = 4;

fn window_of(runtime: &MlxRuntime, first_value: f32) -> mlx_bridge::MlxArray {
    let values: Vec<f32> = (0..WINDOW_LENGTH)
        .map(|row| first_value + row as f32)
        .collect();
    runtime
        .array_from_f32(&values, &[1, WINDOW_LENGTH, 1])
        .expect("a window")
}

/// Builds an eagerly folded indexer layer after a drafted forward of
/// `forwarded_row_count` tokens ending at `total_after` tokens, where every
/// token's synthetic raw key equals its 0-based token position.
fn drafted_indexer_layer(
    runtime: &MlxRuntime,
    total_after: i32,
    forwarded_row_count: i32,
) -> IndexerLayerState {
    let total_before = total_after - forwarded_row_count;
    let blocks_before = total_before / COMPRESS_RATIO;
    let tail_before = total_before % COMPRESS_RATIO;
    let complete_blocks = total_after / COMPRESS_RATIO;
    let tail_after = total_after % COMPRESS_RATIO;

    let block_keys = if complete_blocks == 0 {
        GrowingSequence::empty(runtime, &[1, 1, 0, 1], mlx_bridge::MlxDtype::Float32, 2)
            .expect("empty block keys")
    } else {
        let block_values: Vec<f32> = (0..complete_blocks).map(|block| block as f32).collect();
        let block_rows = runtime
            .array_from_f32(&block_values, &[1, 1, complete_blocks, 1])
            .expect("block keys");
        GrowingSequence::starting_with(runtime, &block_rows, 2).expect("block sequence")
    };
    let mut tail_values = vec![0.0_f32; COMPRESS_RATIO as usize];
    for slot in 0..tail_after {
        tail_values[slot as usize] = (complete_blocks * COMPRESS_RATIO + slot) as f32;
    }
    let tail_keys = runtime
        .array_from_f32(&tail_values, &[1, COMPRESS_RATIO, 1])
        .expect("tail keys");
    let window_start = blocks_before * COMPRESS_RATIO;
    let window_length = tail_before + forwarded_row_count;
    let window_values: Vec<f32> = (window_start..window_start + window_length)
        .map(|pos| pos as f32)
        .collect();
    let drafted_tail_window = runtime
        .array_from_f32(&window_values, &[1, window_length, 1])
        .expect("drafted tail window");
    let mut layer = IndexerLayerState::with_synced_superblocks(
        runtime,
        block_keys,
        tail_keys,
        tail_after,
        total_after,
    )
    .expect("synced indexer layer");
    layer.last_drafted_tail_window = Some(drafted_tail_window);
    layer
}

/// A state after a four-row forward: the window slid by four rows and the
/// one indexer layer holds `key_count` total tokens with its retained drafted
/// tail window.
fn state_after_four_rows(runtime: &MlxRuntime, key_count: i32) -> Qwen4ExpRequestState {
    let mut state = Qwen4ExpRequestState::new(2, vec![7, 8]);
    // Rows 4..=12: the five surviving old rows, then the four forwarded ones.
    state.ngram_convolution_window = Some(window_of(runtime, 4.0));
    state.indexer_by_layer[1] = Some(drafted_indexer_layer(runtime, key_count, 4));
    state
}

fn state_before(runtime: &MlxRuntime) -> Qwen4ExpRequestState {
    let mut state = Qwen4ExpRequestState::new(2, vec![5, 6]);
    // Rows 0..=8.
    state.ngram_convolution_window = Some(window_of(runtime, 0.0));
    state
}

fn four_rows_keeping(kept_row_count: i32) -> KeptDraftedRows {
    KeptDraftedRows {
        forwarded_row_count: 4,
        kept_row_count,
        tokens_per_indexer_block: COMPRESS_RATIO,
    }
}

#[test]
#[file_serial]
fn should_rebuild_the_window_from_the_rows_before_and_the_kept_rows() {
    let runtime = test_runtime();
    let mut state = state_after_four_rows(&runtime, 20);
    state
        .rewind_to_kept_drafted_rows(
            &runtime,
            &state_before(&runtime),
            vec![9, 9],
            four_rows_keeping(2),
        )
        .expect("the rewind");
    let window = state.ngram_convolution_window.expect("a window");
    // Old rows 2..=8, then forwarded rows 9 and 10.
    assert_eq!(
        window.to_vec_f32().expect("window values"),
        vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    );
    assert_eq!(state.ngram_context, vec![9, 9]);
}

#[test]
#[file_serial]
fn should_drop_refused_keys_recover_tail_and_drop_the_block_they_completed() {
    let runtime = test_runtime();
    // Twenty keys make five blocks; dropping two leaves eighteen keys, four blocks, and tail [16, 17].
    let mut state = state_after_four_rows(&runtime, 20);
    state
        .rewind_to_kept_drafted_rows(
            &runtime,
            &state_before(&runtime),
            vec![1, 2],
            four_rows_keeping(2),
        )
        .expect("the rewind");
    let indexer = state.indexer_by_layer[1]
        .as_ref()
        .expect("the indexer layer");
    assert_eq!(indexer.total_token_count, 18);
    assert_eq!(indexer.block_keys.used_rows(), 4);
    assert_eq!(indexer.tail_token_count, 2);
    assert!(indexer.last_drafted_tail_window.is_none());
    let tail_values = indexer.tail_keys.to_vec_f32().expect("tail values");
    assert_eq!(&tail_values[..2], &[16.0, 17.0]);
}

#[test]
#[file_serial]
fn should_rewind_indexer_tail_for_every_pre_forward_alignment_and_kept_prefix() {
    let runtime = test_runtime();
    let before = state_before(&runtime);
    // Test every starting tail alignment (0, 1, 2, 3) with a 5-row drafted block
    // across every possible kept prefix 1..=5.
    for total_before in [16_i32, 17, 18, 19] {
        let forwarded_row_count = 5;
        let total_after = total_before + forwarded_row_count;
        for kept_row_count in 1..=forwarded_row_count {
            let mut state = Qwen4ExpRequestState::new(2, vec![7, 8]);
            state.ngram_convolution_window = Some(window_of(&runtime, forwarded_row_count as f32));
            state.indexer_by_layer[1] = Some(drafted_indexer_layer(
                &runtime,
                total_after,
                forwarded_row_count,
            ));
            state
                .rewind_to_kept_drafted_rows(
                    &runtime,
                    &before,
                    vec![1, 2],
                    KeptDraftedRows {
                        forwarded_row_count,
                        kept_row_count,
                        tokens_per_indexer_block: COMPRESS_RATIO,
                    },
                )
                .expect("rewind succeeds");
            let expected_total = total_before + kept_row_count;
            let expected_blocks = expected_total / COMPRESS_RATIO;
            let expected_tail = expected_total % COMPRESS_RATIO;
            let indexer = state.indexer_by_layer[1].as_ref().expect("indexer");
            assert_eq!(indexer.total_token_count, expected_total);
            assert_eq!(indexer.block_keys.used_rows(), expected_blocks);
            assert_eq!(indexer.tail_token_count, expected_tail);
            assert!(indexer.last_drafted_tail_window.is_none());
            if expected_tail > 0 {
                let tail_values = indexer.tail_keys.to_vec_f32().expect("tail vec");
                let expected_tail_values: Vec<f32> = (expected_blocks * COMPRESS_RATIO
                    ..expected_total)
                    .map(|position| position as f32)
                    .collect();
                assert_eq!(
                    &tail_values[..expected_tail as usize],
                    expected_tail_values.as_slice(),
                    "total_before={total_before}, kept={kept_row_count}"
                );
            }
        }
    }
}

#[test]
#[file_serial]
fn should_change_nothing_when_every_row_is_kept_and_release_retained_window() {
    let runtime = test_runtime();
    let mut state = state_after_four_rows(&runtime, 20);
    state
        .rewind_to_kept_drafted_rows(
            &runtime,
            &state_before(&runtime),
            vec![1, 2],
            four_rows_keeping(4),
        )
        .expect("keeping every row");
    assert_eq!(
        state.ngram_context,
        vec![7, 8],
        "the history after the forward stays"
    );
    let indexer = state.indexer_by_layer[1].as_ref().expect("indexer");
    assert_eq!(indexer.total_token_count, 20);
    assert_eq!(indexer.block_keys.used_rows(), 5);
    assert!(
        indexer.last_drafted_tail_window.is_none(),
        "retained indexer tail window must release even when all rows are kept"
    );
}

#[test]
#[file_serial]
fn should_start_from_zeros_when_the_forward_was_the_first() {
    let runtime = test_runtime();
    let mut state = state_after_four_rows(&runtime, 4);
    let mut fresh_before = Qwen4ExpRequestState::new(2, vec![0, 0]);
    fresh_before.ngram_convolution_window = None;
    state
        .rewind_to_kept_drafted_rows(&runtime, &fresh_before, vec![1, 2], four_rows_keeping(1))
        .expect("the rewind");
    let window = state.ngram_convolution_window.expect("a window");
    assert_eq!(
        window.to_vec_f32().expect("window values"),
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0]
    );
    let indexer = state.indexer_by_layer[1].as_ref().expect("indexer");
    assert_eq!(indexer.total_token_count, 1);
    assert_eq!(indexer.block_keys.used_rows(), 0);
    assert_eq!(indexer.tail_token_count, 1);
    assert_eq!(indexer.tail_keys.to_vec_f32().expect("tail")[0], 0.0);
}

#[test]
#[file_serial]
fn should_refuse_keeping_no_row_more_rows_than_forwarded_or_a_block_past_the_window() {
    let runtime = test_runtime();
    let before = state_before(&runtime);
    for refused_rows in [
        four_rows_keeping(0),
        four_rows_keeping(5),
        KeptDraftedRows {
            forwarded_row_count: WINDOW_LENGTH + 1,
            kept_row_count: 1,
            tokens_per_indexer_block: COMPRESS_RATIO,
        },
    ] {
        let mut state = state_after_four_rows(&runtime, 20);
        assert!(
            state
                .rewind_to_kept_drafted_rows(&runtime, &before, vec![1, 2], refused_rows)
                .is_err(),
            "{refused_rows:?}"
        );
    }
}

#[test]
#[file_serial]
fn should_reject_missing_or_mismatched_retained_indexer_tail_window() {
    let runtime = test_runtime();
    let before = state_before(&runtime);

    let mut missing_window_state = state_after_four_rows(&runtime, 20);
    missing_window_state.indexer_by_layer[1]
        .as_mut()
        .expect("indexer")
        .last_drafted_tail_window = None;
    assert!(
        missing_window_state
            .rewind_to_kept_drafted_rows(&runtime, &before, vec![1, 2], four_rows_keeping(2))
            .is_err(),
        "missing retained indexer tail window must fail closed when kept tail is non-empty"
    );

    let mut wrong_shape_state = state_after_four_rows(&runtime, 20);
    wrong_shape_state.indexer_by_layer[1]
        .as_mut()
        .expect("indexer")
        .last_drafted_tail_window =
        Some(runtime.array_from_f32(&[0.0; 2], &[1, 2, 1]).expect("bad"));
    assert!(
        wrong_shape_state
            .rewind_to_kept_drafted_rows(&runtime, &before, vec![1, 2], four_rows_keeping(2))
            .is_err(),
        "mismatched retained indexer tail window shape must fail closed"
    );
}

/// Positive & boundary: a 16-row wide context-copy block over a 9-row n-gram
/// window rewinds cleanly to any kept prefix (1, 5, 9, 12, 16) when the full
/// `[window_before, forwarded_rows]` input was retained, and releases it.
#[test]
#[file_serial]
fn should_rewind_a_wide_drafted_block_longer_than_the_ngram_window_using_retained_input() {
    let runtime = test_runtime();
    let forwarded_row_count = 16_i32;
    let total_input_length = WINDOW_LENGTH + forwarded_row_count;
    let full_input_values: Vec<f32> = (0..total_input_length).map(|row| row as f32).collect();
    let before = state_before(&runtime);

    for kept_row_count in [1_i32, 5, WINDOW_LENGTH, 12, forwarded_row_count] {
        let mut state = Qwen4ExpRequestState::new(2, vec![7, 8]);
        state.ngram_convolution_window = Some(window_of(&runtime, forwarded_row_count as f32));
        state.last_drafted_convolution_input = Some(
            runtime
                .array_from_f32(&full_input_values, &[1, total_input_length, 1])
                .expect("retained convolution input"),
        );
        state
            .rewind_to_kept_drafted_rows(
                &runtime,
                &before,
                vec![9, 9],
                KeptDraftedRows {
                    forwarded_row_count,
                    kept_row_count,
                    tokens_per_indexer_block: COMPRESS_RATIO,
                },
            )
            .expect("wide block rewind should succeed");
        assert!(
            state.last_drafted_convolution_input.is_none(),
            "retained input must be released after rewind"
        );
        let expected_window: Vec<f32> = (kept_row_count..kept_row_count + WINDOW_LENGTH)
            .map(|row| row as f32)
            .collect();
        let actual_window = state
            .ngram_convolution_window
            .expect("rewound window")
            .to_vec_f32()
            .expect("window values");
        assert_eq!(actual_window, expected_window, "kept={kept_row_count}");
    }
}

/// Negative: a retained convolution input whose sequence length does not match
/// `window_length + forwarded_row_count` must fail closed.
#[test]
#[file_serial]
fn should_reject_retained_convolution_input_with_mismatched_shape() {
    let runtime = test_runtime();
    let before = state_before(&runtime);
    let mut state = Qwen4ExpRequestState::new(2, vec![7, 8]);
    state.ngram_convolution_window = Some(window_of(&runtime, 16.0));
    state.last_drafted_convolution_input = Some(window_of(&runtime, 0.0));

    let error = state
        .rewind_to_kept_drafted_rows(
            &runtime,
            &before,
            vec![1, 2],
            KeptDraftedRows {
                forwarded_row_count: 16,
                kept_row_count: 4,
                tokens_per_indexer_block: COMPRESS_RATIO,
            },
        )
        .expect_err("mismatched retained input must fail closed");
    assert!(
        error
            .to_string()
            .contains("retained n-gram convolution input shape")
    );
}
