use super::{
    GraphShapeError, broadcast_dimensions, concatenated_dimensions, convolution_dimensions,
    matmul_dimensions, reduced_dimensions, reshaped_dimensions, resolved_axis, sliced_dimensions,
    split_dimensions, transposed_dimensions,
};

#[test]
fn should_resolve_axes_broadcast_operands_reduce_and_contract_batched_matrices() {
    assert_eq!(resolved_axis("softmax", -1, 4), Ok(3));
    assert_eq!(resolved_axis("softmax", 0, 4), Ok(0));
    assert!(resolved_axis("softmax", 4, 4).is_err());
    assert!(resolved_axis("softmax", -5, 4).is_err());

    assert_eq!(
        broadcast_dimensions("mul", &[1, 2048, 1, 64], &[1, 2048, 1, 1]),
        Ok(vec![1, 2048, 1, 64])
    );
    assert_eq!(broadcast_dimensions("add", &[3, 4], &[]), Ok(vec![3, 4]));
    assert_eq!(
        broadcast_dimensions("add", &[2, 3, 4], &[4]),
        Ok(vec![2, 3, 4])
    );
    assert!(matches!(
        broadcast_dimensions("add", &[1, 3], &[1, 4]),
        Err(GraphShapeError::NotBroadcastable { .. })
    ));

    assert_eq!(
        reduced_dimensions("reduce_sum", &[1, 16, 128, 64], &[2]),
        Ok(vec![1, 16, 1, 64])
    );

    assert_eq!(
        matmul_dimensions("matmul", &[16, 64, 128], &[16, 64, 128], false, true),
        Ok(vec![16, 64, 64])
    );
    assert_eq!(
        matmul_dimensions("matmul", &[16, 128, 64], &[1, 128, 32], true, false),
        Ok(vec![16, 64, 32])
    );
    assert!(matmul_dimensions("matmul", &[4, 3], &[4, 3], false, false).is_err());
    assert!(matmul_dimensions("matmul", &[3], &[3, 1], false, false).is_err());
}

#[test]
fn should_reshape_transpose_slice_concatenate_and_split_valid_shapes() {
    assert_eq!(
        reshaped_dimensions("reshape", &[1, 2048, 1, 8], &[16, 128, 8]),
        Ok(vec![16, 128, 8])
    );
    assert_eq!(
        transposed_dimensions("transpose", &[2, 3, 4], &[2, 0, 1]),
        Ok(vec![4, 2, 3])
    );
    assert_eq!(
        sliced_dimensions(
            "slice",
            &[1, 6144, 1, 8],
            &[0, 4096, 0, 0],
            &[1, 2048, 1, 8],
        ),
        Ok(vec![1, 2048, 1, 8])
    );
    assert_eq!(
        concatenated_dimensions("concat", &[&[1, 512, 1, 2048], &[1, 512, 1, 64]], 3),
        Ok(vec![1, 512, 1, 2112])
    );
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
fn should_size_depthwise_and_grouped_convolutions_and_reject_invalid_structural_shapes() {
    assert_eq!(
        convolution_dimensions(
            "conv",
            &[1, 6144, 1, 64],
            &[6144, 1, 1, 4],
            [0, 0, 3, 0],
            6144,
        ),
        Ok(vec![1, 6144, 1, 64])
    );
    assert_eq!(
        convolution_dimensions("conv", &[1, 2048, 1, 8], &[2048, 512, 1, 1], [0; 4], 4),
        Ok(vec![1, 2048, 1, 8])
    );
    assert!(convolution_dimensions("conv", &[1, 10, 1, 8], &[10, 3, 1, 1], [0; 4], 3).is_err());
    assert!(convolution_dimensions("conv", &[1, 10, 1, 8], &[10, 10, 1, 1], [0; 4], 0).is_err());

    assert!(reshaped_dimensions("reshape", &[1, 2048, 1, 8], &[16, 128, 7]).is_err());
    assert!(transposed_dimensions("transpose", &[2, 3, 4], &[0, 0, 1]).is_err());
    assert!(transposed_dimensions("transpose", &[2, 3, 4], &[0, 1]).is_err());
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
    assert!(concatenated_dimensions("concat", &[&[1, 512, 1, 8], &[1, 256, 1, 8]], 3).is_err());
    assert!(concatenated_dimensions("concat", &[], 0).is_err());

    assert!(matches!(
        split_dimensions("split", &[1, 16, 1, 8], 4, 2),
        Err(GraphShapeError::AxisOutOfRange {
            axis: 4,
            rank: 4,
            ..
        })
    ));
    for invalid_part_count in [0, 3] {
        assert!(matches!(
            split_dimensions("split", &[1, 16, 1, 8], 1, invalid_part_count),
            Err(GraphShapeError::Mismatch { .. })
        ));
    }
}
