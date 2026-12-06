use super::{
    GraphShapeError, broadcast_dimensions, concatenated_dimensions, convolution_dimensions,
    matmul_dimensions, reduced_dimensions, reshaped_dimensions, resolved_axis, sliced_dimensions,
    split_dimensions, transposed_dimensions,
};

#[test]
fn should_broadcast_a_per_channel_vector_over_tokens() {
    assert_eq!(
        broadcast_dimensions("mul", &[1, 2048, 1, 64], &[1, 2048, 1, 1]),
        Ok(vec![1, 2048, 1, 64])
    );
}

#[test]
fn should_broadcast_a_scalar_and_a_lower_rank_operand() {
    assert_eq!(broadcast_dimensions("add", &[3, 4], &[]), Ok(vec![3, 4]));
    assert_eq!(
        broadcast_dimensions("add", &[2, 3, 4], &[4]),
        Ok(vec![2, 3, 4])
    );
}

#[test]
fn should_refuse_sizes_that_do_not_broadcast() {
    assert!(matches!(
        broadcast_dimensions("add", &[1, 3], &[1, 4]),
        Err(GraphShapeError::NotBroadcastable { .. })
    ));
}

#[test]
fn should_resolve_negative_axes_and_refuse_axes_outside_the_rank() {
    assert_eq!(resolved_axis("softmax", -1, 4), Ok(3));
    assert_eq!(resolved_axis("softmax", 0, 4), Ok(0));
    assert!(resolved_axis("softmax", 4, 4).is_err());
    assert!(resolved_axis("softmax", -5, 4).is_err());
}

#[test]
fn should_keep_reduced_axes_as_size_one() {
    assert_eq!(
        reduced_dimensions("reduce_sum", &[1, 16, 128, 64], &[2]),
        Ok(vec![1, 16, 1, 64])
    );
}

#[test]
fn should_multiply_batched_matrices_with_transposes() {
    assert_eq!(
        matmul_dimensions("matmul", &[16, 64, 128], &[16, 64, 128], false, true),
        Ok(vec![16, 64, 64])
    );
    assert_eq!(
        matmul_dimensions("matmul", &[16, 128, 64], &[1, 128, 32], true, false),
        Ok(vec![16, 64, 32])
    );
}

#[test]
fn should_refuse_a_matmul_whose_inner_sizes_differ_or_whose_rank_is_one() {
    assert!(matmul_dimensions("matmul", &[4, 3], &[4, 3], false, false).is_err());
    assert!(matmul_dimensions("matmul", &[3], &[3, 1], false, false).is_err());
}

#[test]
fn should_reshape_only_when_the_element_count_is_kept() {
    assert_eq!(
        reshaped_dimensions("reshape", &[1, 2048, 1, 8], &[16, 128, 8]),
        Ok(vec![16, 128, 8])
    );
    assert!(reshaped_dimensions("reshape", &[1, 2048, 1, 8], &[16, 128, 7]).is_err());
}

#[test]
fn should_transpose_and_refuse_a_repeated_axis() {
    assert_eq!(
        transposed_dimensions("transpose", &[2, 3, 4], &[2, 0, 1]),
        Ok(vec![4, 2, 3])
    );
    assert!(transposed_dimensions("transpose", &[2, 3, 4], &[0, 0, 1]).is_err());
    assert!(transposed_dimensions("transpose", &[2, 3, 4], &[0, 1]).is_err());
}

#[test]
fn should_slice_up_to_the_last_element_and_refuse_beyond_it() {
    assert_eq!(
        sliced_dimensions(
            "slice",
            &[1, 6144, 1, 8],
            &[0, 4096, 0, 0],
            &[1, 2048, 1, 8]
        ),
        Ok(vec![1, 2048, 1, 8])
    );
    assert!(
        sliced_dimensions(
            "slice",
            &[1, 6144, 1, 8],
            &[0, 4097, 0, 0],
            &[1, 2048, 1, 8]
        )
        .is_err()
    );
    assert!(sliced_dimensions("slice", &[4], &[0], &[0]).is_err());
}

#[test]
fn should_concatenate_along_one_axis_when_the_others_agree() {
    assert_eq!(
        concatenated_dimensions("concat", &[&[1, 512, 1, 2048], &[1, 512, 1, 64]], 3),
        Ok(vec![1, 512, 1, 2112])
    );
    assert!(concatenated_dimensions("concat", &[&[1, 512, 1, 8], &[1, 256, 1, 8]], 3).is_err());
    assert!(concatenated_dimensions("concat", &[], 0).is_err());
}

#[test]
fn should_size_a_causal_depthwise_convolution_like_its_input() {
    // Kernel 4 along tokens, padded three on the left: one output per token.
    assert_eq!(
        convolution_dimensions(
            "conv",
            &[1, 6144, 1, 64],
            &[6144, 1, 1, 4],
            [0, 0, 3, 0],
            6144
        ),
        Ok(vec![1, 6144, 1, 64])
    );
}

#[test]
fn should_size_a_grouped_pointwise_convolution() {
    assert_eq!(
        convolution_dimensions("conv", &[1, 2048, 1, 8], &[2048, 512, 1, 1], [0; 4], 4),
        Ok(vec![1, 2048, 1, 8])
    );
}

#[test]
fn should_refuse_a_convolution_whose_groups_do_not_divide_the_channels() {
    assert!(convolution_dimensions("conv", &[1, 10, 1, 8], &[10, 3, 1, 1], [0; 4], 3).is_err());
    assert!(convolution_dimensions("conv", &[1, 10, 1, 8], &[10, 10, 1, 1], [0; 4], 0).is_err());
}

#[test]
fn should_split_an_axis_into_equal_parts() {
    assert_eq!(
        split_dimensions("split", &[1, 16, 1, 8], 1, 4),
        Ok(vec![1, 4, 1, 8])
    );
    assert_eq!(
        split_dimensions("split", &[1, 16, 1, 8], 1, 1),
        Ok(vec![1, 16, 1, 8])
    );
}

#[test]
fn should_refuse_invalid_split_axes_and_uneven_split_counts() {
    assert!(matches!(
        split_dimensions("split", &[1, 16, 1, 8], 4, 2),
        Err(GraphShapeError::AxisOutOfRange {
            axis: 4,
            rank: 4,
            ..
        })
    ));
    assert!(matches!(
        split_dimensions("split", &[1, 16, 1, 8], 1, 0),
        Err(GraphShapeError::Mismatch { .. })
    ));
    assert!(matches!(
        split_dimensions("split", &[1, 16, 1, 8], 1, 3),
        Err(GraphShapeError::Mismatch { .. })
    ));
}
