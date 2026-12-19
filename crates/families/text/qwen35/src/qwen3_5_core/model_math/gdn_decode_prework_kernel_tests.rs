//! Unit contracts for the pure pieces of the fused decode prework launch: the
//! output shapes, the launch grid, and the short-return error. The launch
//! itself and the unpacking of real outputs need live GPU work and are covered
//! by the direct-MLX numerics contract.

use super::{
    KEPT_STATE_ROW_COUNT, LANE_COUNT, MAX_FUSED_TOKEN_COUNT, PreworkShape,
    is_gdn_decode_prework_eligible, is_valid_input_column_count, prework_launch_grid,
    prework_output_shapes, unpack_prework_outputs,
};
use mlx_bridge::MlxDtype;
use runtime_integration::MlxRuntimeError;

const KEY_HEAD_COUNT: i32 = 16;
const VALUE_HEAD_COUNT: i32 = 32;
const HEAD_DIMENSION: i32 = 128;
const CONVOLUTION_DIMENSION: i32 =
    2 * KEY_HEAD_COUNT * HEAD_DIMENSION + VALUE_HEAD_COUNT * HEAD_DIMENSION;

fn decode_step_shape(token_count: i32) -> PreworkShape {
    PreworkShape {
        batch_size: 1,
        token_count,
        convolution_dimension: CONVOLUTION_DIMENSION,
    }
}

#[test]
fn should_shape_queries_and_keys_by_key_heads_and_values_by_value_heads() {
    let [
        queries_shape,
        keys_shape,
        values_shape,
        _next_convolution_state_shape,
    ] = prework_output_shapes(
        &decode_step_shape(4),
        KEY_HEAD_COUNT,
        VALUE_HEAD_COUNT,
        HEAD_DIMENSION,
    );

    assert_eq!(queries_shape, [1, 4, KEY_HEAD_COUNT, HEAD_DIMENSION]);
    assert_eq!(keys_shape, [1, 4, KEY_HEAD_COUNT, HEAD_DIMENSION]);
    assert_eq!(values_shape, [1, 4, VALUE_HEAD_COUNT, HEAD_DIMENSION]);
}

#[test]
fn should_keep_the_rolling_rows_in_the_next_convolution_state_whatever_the_token_count() {
    for token_count in [1, KEPT_STATE_ROW_COUNT + 1] {
        let [_queries, _keys, _values, next_convolution_state_shape] = prework_output_shapes(
            &decode_step_shape(token_count),
            KEY_HEAD_COUNT,
            VALUE_HEAD_COUNT,
            HEAD_DIMENSION,
        );

        assert_eq!(
            next_convolution_state_shape,
            [1, KEPT_STATE_ROW_COUNT, CONVOLUTION_DIMENSION],
            "state shape for {token_count} token rows"
        );
    }
}

#[test]
fn should_launch_one_threadgroup_per_token_row_and_logical_head() {
    let launch_grid = prework_launch_grid(&decode_step_shape(4), KEY_HEAD_COUNT, VALUE_HEAD_COUNT);

    assert_eq!(
        launch_grid,
        [LANE_COUNT, 4, 2 * KEY_HEAD_COUNT + VALUE_HEAD_COUNT]
    );
}

#[test]
fn should_launch_a_single_row_for_a_one_token_decode_step() {
    let launch_grid = prework_launch_grid(&decode_step_shape(1), KEY_HEAD_COUNT, VALUE_HEAD_COUNT);

    assert_eq!(launch_grid[1], 1);
}

#[test]
fn should_tile_prefill_spans_into_thirty_two_row_sliding_window_blocks() {
    let below_threshold_grid =
        prework_launch_grid(&decode_step_shape(31), KEY_HEAD_COUNT, VALUE_HEAD_COUNT);
    let exact_threshold_grid =
        prework_launch_grid(&decode_step_shape(32), KEY_HEAD_COUNT, VALUE_HEAD_COUNT);
    let aligned_grid =
        prework_launch_grid(&decode_step_shape(2048), KEY_HEAD_COUNT, VALUE_HEAD_COUNT);
    let tail_grid = prework_launch_grid(&decode_step_shape(2050), KEY_HEAD_COUNT, VALUE_HEAD_COUNT);
    let max_span_grid =
        prework_launch_grid(&decode_step_shape(16_384), KEY_HEAD_COUNT, VALUE_HEAD_COUNT);

    assert_eq!(below_threshold_grid[1], 31);
    assert_eq!(exact_threshold_grid[1], 1);
    assert_eq!(aligned_grid[1], 64);
    assert_eq!(tail_grid[1], 65);
    assert_eq!(max_span_grid[1], 512);
}

#[test]
fn should_name_the_queries_as_the_missing_output_when_the_kernel_returned_nothing() {
    let Err(unpack_error) = unpack_prework_outputs(Vec::new()) else {
        panic!("an empty kernel return must not unpack");
    };

    match unpack_error {
        MlxRuntimeError::RuntimeOperation { description, .. } => {
            assert_eq!(
                description,
                "the fused prework kernel did not return normalized queries"
            );
        }
        other_error => panic!("expected a runtime operation error, got {other_error:?}"),
    }
}

#[test]
fn should_accept_aligned_trailing_columns_and_reject_narrow_or_unaligned_inputs() {
    // Positive: exact match and aligned fused [qkv; z; b; a] stride (12,352 cols).
    assert!(is_valid_input_column_count(
        CONVOLUTION_DIMENSION,
        CONVOLUTION_DIMENSION,
        false
    ));
    assert!(is_valid_input_column_count(
        CONVOLUTION_DIMENSION,
        CONVOLUTION_DIMENSION,
        true
    ));
    assert!(is_valid_input_column_count(
        CONVOLUTION_DIMENSION + 4_160,
        CONVOLUTION_DIMENSION,
        true
    ));

    // Boundary: smallest aligned trailing stride (+4 channels).
    assert!(is_valid_input_column_count(
        CONVOLUTION_DIMENSION + 4,
        CONVOLUTION_DIMENSION,
        true
    ));

    // Negative: trailing columns disallowed, unaligned stride, or narrower than C.
    assert!(!is_valid_input_column_count(
        CONVOLUTION_DIMENSION + 4,
        CONVOLUTION_DIMENSION,
        false
    ));
    assert!(!is_valid_input_column_count(
        CONVOLUTION_DIMENSION + 2,
        CONVOLUTION_DIMENSION,
        true
    ));
    assert!(!is_valid_input_column_count(
        CONVOLUTION_DIMENSION - 4,
        CONVOLUTION_DIMENSION,
        true
    ));
}

#[test]
fn should_decline_decode_prework_eligibility_when_kernel_absent_or_parameters_out_of_bounds() {
    assert!(!is_gdn_decode_prework_eligible(
        None,
        1,
        MlxDtype::BFloat16,
        HEAD_DIMENSION,
    ));
    assert!(!is_gdn_decode_prework_eligible(
        None,
        0,
        MlxDtype::BFloat16,
        HEAD_DIMENSION,
    ));
    assert!(!is_gdn_decode_prework_eligible(
        None,
        MAX_FUSED_TOKEN_COUNT + 1,
        MlxDtype::BFloat16,
        HEAD_DIMENSION,
    ));
    assert!(!is_gdn_decode_prework_eligible(
        None,
        1,
        MlxDtype::Float16,
        HEAD_DIMENSION,
    ));
    assert!(!is_gdn_decode_prework_eligible(
        None,
        1,
        MlxDtype::BFloat16,
        HEAD_DIMENSION / 2,
    ));
}
