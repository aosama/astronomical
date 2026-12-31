//! Unit contracts for the pure launch-geometry, eligibility, and output-unpack
//! logic of the fused draft-tree GDN prework kernel.

use super::{
    LANE_COUNT, MAX_FUSED_TREE_ROW_COUNT, SUPPORTED_CONVOLUTION_WINDOW, SUPPORTED_HEAD_DIMENSION,
    TreePreworkShape, is_gdn_tree_prework_eligible, tree_prework_launch_grid,
    tree_prework_output_shapes, unpack_tree_prework_outputs,
};
use mlx_bridge::MlxDtype;
use runtime_integration::MlxRuntimeError;

const KEY_HEAD_COUNT: i32 = 16;
const VALUE_HEAD_COUNT: i32 = 64;
const HEAD_DIMENSION: i32 = 128;
const CONVOLUTION_DIMENSION: i32 =
    2 * KEY_HEAD_COUNT * HEAD_DIMENSION + VALUE_HEAD_COUNT * HEAD_DIMENSION;

fn tree_shape(row_count: i32) -> TreePreworkShape {
    TreePreworkShape {
        row_count,
        convolution_dimension: CONVOLUTION_DIMENSION,
    }
}

#[test]
fn should_shape_tree_queries_keys_and_values_by_their_head_counts() {
    let [queries_shape, keys_shape, values_shape] = tree_prework_output_shapes(
        &tree_shape(8),
        KEY_HEAD_COUNT,
        VALUE_HEAD_COUNT,
        HEAD_DIMENSION,
    );

    assert_eq!(queries_shape, [1, 8, KEY_HEAD_COUNT, HEAD_DIMENSION]);
    assert_eq!(keys_shape, [1, 8, KEY_HEAD_COUNT, HEAD_DIMENSION]);
    assert_eq!(values_shape, [1, 8, VALUE_HEAD_COUNT, HEAD_DIMENSION]);
}

#[test]
fn should_launch_one_threadgroup_per_tree_row_and_logical_head() {
    let launch_grid = tree_prework_launch_grid(&tree_shape(8), KEY_HEAD_COUNT, VALUE_HEAD_COUNT);

    assert_eq!(
        launch_grid,
        [LANE_COUNT, 8, 2 * KEY_HEAD_COUNT + VALUE_HEAD_COUNT]
    );
}

#[test]
fn should_cover_minimum_and_maximum_tree_row_boundaries_in_shapes_and_grid() {
    for boundary_row_count in [1, MAX_FUSED_TREE_ROW_COUNT] {
        let shape = tree_shape(boundary_row_count);
        let [queries_shape, keys_shape, values_shape] =
            tree_prework_output_shapes(&shape, KEY_HEAD_COUNT, VALUE_HEAD_COUNT, HEAD_DIMENSION);
        let launch_grid = tree_prework_launch_grid(&shape, KEY_HEAD_COUNT, VALUE_HEAD_COUNT);

        assert_eq!(
            queries_shape,
            [1, boundary_row_count, KEY_HEAD_COUNT, HEAD_DIMENSION]
        );
        assert_eq!(
            keys_shape,
            [1, boundary_row_count, KEY_HEAD_COUNT, HEAD_DIMENSION]
        );
        assert_eq!(
            values_shape,
            [1, boundary_row_count, VALUE_HEAD_COUNT, HEAD_DIMENSION]
        );
        assert_eq!(
            launch_grid,
            [
                LANE_COUNT,
                boundary_row_count,
                2 * KEY_HEAD_COUNT + VALUE_HEAD_COUNT
            ]
        );
    }
}

#[test]
fn should_decline_eligibility_when_kernel_is_absent_or_parameters_exceed_bounds() {
    assert!(!is_gdn_tree_prework_eligible(
        None,
        4,
        MlxDtype::BFloat16,
        SUPPORTED_HEAD_DIMENSION,
        SUPPORTED_CONVOLUTION_WINDOW,
    ));
    assert!(!is_gdn_tree_prework_eligible(
        None,
        0,
        MlxDtype::BFloat16,
        SUPPORTED_HEAD_DIMENSION,
        SUPPORTED_CONVOLUTION_WINDOW,
    ));
    assert!(!is_gdn_tree_prework_eligible(
        None,
        MAX_FUSED_TREE_ROW_COUNT + 1,
        MlxDtype::BFloat16,
        SUPPORTED_HEAD_DIMENSION,
        SUPPORTED_CONVOLUTION_WINDOW,
    ));
}

#[test]
fn should_name_the_queries_as_missing_when_tree_kernel_returns_no_outputs() {
    let Err(unpack_error) = unpack_tree_prework_outputs(Vec::new()) else {
        panic!("an empty kernel return must fail unpacking");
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
