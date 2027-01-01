use model_primitives::synthetic_weights_test_support::initialize_test_runtime as test_runtime;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use super::KeptDraftedRows;
use crate::qwen4_exp::growing_sequence::GrowingSequence;
use crate::qwen4_exp::request_state::{IndexerLayerState, Qwen4ExpRequestState};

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

fn assert_window_and_indexer_block_rewind(runtime: &MlxRuntime, before: &Qwen4ExpRequestState) {
    let mut state = state_after_four_rows(runtime, 20);
    state
        .rewind_to_kept_drafted_rows(runtime, before, vec![9, 9], four_rows_keeping(2))
        .expect("the rewind");
    assert_eq!(
        state
            .ngram_convolution_window
            .expect("a window")
            .to_vec_f32()
            .expect("window values"),
        vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    );
    assert_eq!(state.ngram_context, vec![9, 9]);
    let indexer = state.indexer_by_layer[1]
        .as_ref()
        .expect("the indexer layer");
    assert_eq!(indexer.total_token_count, 18);
    assert_eq!(indexer.block_keys.used_rows(), 4);
    assert_eq!(indexer.tail_token_count, 2);
    assert!(indexer.last_drafted_tail_window.is_none());
    assert_eq!(&indexer.tail_keys.to_vec_f32().unwrap()[..2], &[16.0, 17.0]);

    let mut all_kept = state_after_four_rows(runtime, 20);
    all_kept
        .rewind_to_kept_drafted_rows(runtime, before, vec![1, 2], four_rows_keeping(4))
        .expect("keeping every row");
    assert_eq!(all_kept.ngram_context, vec![7, 8]);
    let kept_indexer = all_kept.indexer_by_layer[1].as_ref().unwrap();
    assert_eq!(
        (
            kept_indexer.total_token_count,
            kept_indexer.block_keys.used_rows()
        ),
        (20, 5)
    );
    assert!(kept_indexer.last_drafted_tail_window.is_none());

    let mut first_forward = state_after_four_rows(runtime, 4);
    let mut fresh_before = Qwen4ExpRequestState::new(2, vec![0, 0]);
    fresh_before.ngram_convolution_window = None;
    first_forward
        .rewind_to_kept_drafted_rows(runtime, &fresh_before, vec![1, 2], four_rows_keeping(1))
        .expect("first forward rewind");
    assert_eq!(
        first_forward
            .ngram_convolution_window
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0]
    );
    let first_indexer = first_forward.indexer_by_layer[1].as_ref().unwrap();
    assert_eq!(
        (
            first_indexer.total_token_count,
            first_indexer.tail_token_count
        ),
        (1, 1)
    );
    assert_eq!(first_indexer.tail_keys.to_vec_f32().unwrap()[0], 0.0);
}

fn assert_indexer_tail_alignments_and_wide_block(
    runtime: &MlxRuntime,
    before: &Qwen4ExpRequestState,
) {
    for total_before in [16_i32, 17, 18, 19] {
        let forwarded_row_count = 5;
        for kept_row_count in [1_i32, 3, 5] {
            let mut state = Qwen4ExpRequestState::new(2, vec![7, 8]);
            state.ngram_convolution_window = Some(window_of(runtime, forwarded_row_count as f32));
            state.indexer_by_layer[1] = Some(drafted_indexer_layer(
                runtime,
                total_before + forwarded_row_count,
                forwarded_row_count,
            ));
            state
                .rewind_to_kept_drafted_rows(
                    runtime,
                    before,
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
            let indexer = state.indexer_by_layer[1].as_ref().unwrap();
            assert_eq!(indexer.total_token_count, expected_total);
            assert_eq!(indexer.block_keys.used_rows(), expected_blocks);
            assert_eq!(indexer.tail_token_count, expected_tail);
            if expected_tail > 0 {
                let tail_values = indexer.tail_keys.to_vec_f32().unwrap();
                let expected_tail_values: Vec<f32> = (expected_blocks * COMPRESS_RATIO
                    ..expected_total)
                    .map(|position| position as f32)
                    .collect();
                assert_eq!(
                    &tail_values[..expected_tail as usize],
                    expected_tail_values.as_slice()
                );
            }
        }
    }

    let forwarded_row_count = 16_i32;
    let total_input_length = WINDOW_LENGTH + forwarded_row_count;
    let full_input_values: Vec<f32> = (0..total_input_length).map(|row| row as f32).collect();
    for kept_row_count in [1_i32, WINDOW_LENGTH, 12, forwarded_row_count] {
        let mut state = Qwen4ExpRequestState::new(2, vec![7, 8]);
        state.ngram_convolution_window = Some(window_of(runtime, forwarded_row_count as f32));
        state.last_drafted_convolution_input = Some(
            runtime
                .array_from_f32(&full_input_values, &[1, total_input_length, 1])
                .unwrap(),
        );
        state
            .rewind_to_kept_drafted_rows(
                runtime,
                before,
                vec![9, 9],
                KeptDraftedRows {
                    forwarded_row_count,
                    kept_row_count,
                    tokens_per_indexer_block: COMPRESS_RATIO,
                },
            )
            .expect("wide block rewind succeeds");
        assert!(state.last_drafted_convolution_input.is_none());
        let expected_window: Vec<f32> = (kept_row_count..kept_row_count + WINDOW_LENGTH)
            .map(|row| row as f32)
            .collect();
        assert_eq!(
            state
                .ngram_convolution_window
                .unwrap()
                .to_vec_f32()
                .unwrap(),
            expected_window
        );
    }
}

fn assert_rewind_refusals(runtime: &MlxRuntime, before: &Qwen4ExpRequestState) {
    for refused_rows in [
        four_rows_keeping(0),
        four_rows_keeping(5),
        KeptDraftedRows {
            forwarded_row_count: WINDOW_LENGTH + 1,
            kept_row_count: 1,
            tokens_per_indexer_block: COMPRESS_RATIO,
        },
    ] {
        let mut state = state_after_four_rows(runtime, 20);
        assert!(
            state
                .rewind_to_kept_drafted_rows(runtime, before, vec![1, 2], refused_rows)
                .is_err()
        );
    }

    let mut missing_window = state_after_four_rows(runtime, 20);
    missing_window.indexer_by_layer[1]
        .as_mut()
        .unwrap()
        .last_drafted_tail_window = None;
    assert!(
        missing_window
            .rewind_to_kept_drafted_rows(runtime, before, vec![1, 2], four_rows_keeping(2))
            .is_err()
    );

    let mut wrong_shape = state_after_four_rows(runtime, 20);
    wrong_shape.indexer_by_layer[1]
        .as_mut()
        .unwrap()
        .last_drafted_tail_window = Some(runtime.array_from_f32(&[0.0; 2], &[1, 2, 1]).unwrap());
    assert!(
        wrong_shape
            .rewind_to_kept_drafted_rows(runtime, before, vec![1, 2], four_rows_keeping(2))
            .is_err()
    );

    let mut bad_conv = Qwen4ExpRequestState::new(2, vec![7, 8]);
    bad_conv.ngram_convolution_window = Some(window_of(runtime, 16.0));
    bad_conv.last_drafted_convolution_input = Some(window_of(runtime, 0.0));
    assert!(
        bad_conv
            .rewind_to_kept_drafted_rows(
                runtime,
                before,
                vec![1, 2],
                KeptDraftedRows {
                    forwarded_row_count: 16,
                    kept_row_count: 4,
                    tokens_per_indexer_block: COMPRESS_RATIO,
                },
            )
            .expect_err("mismatched retained input must fail closed")
            .to_string()
            .contains("retained n-gram convolution input shape")
    );
}

#[test]
#[file_serial]
fn should_rewind_drafted_rows_across_alignments_wide_blocks_and_refusals() {
    let runtime = test_runtime();
    let before = state_before(&runtime);
    assert_window_and_indexer_block_rewind(&runtime, &before);
    assert_indexer_tail_alignments_and_wide_block(&runtime, &before);
    assert_rewind_refusals(&runtime, &before);
}
