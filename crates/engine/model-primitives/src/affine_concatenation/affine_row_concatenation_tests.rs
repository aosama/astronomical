use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use super::{
    FUSED_OUTPUT_ROW_ALIGNMENT, QuantizedAffineSlice, concatenate_quantized_affine_rows,
    concatenate_unquantized_rows, second_axis_of,
};
use crate::synthetic_weights_test_support::initialize_test_runtime;

fn random_bf16(runtime: &MlxRuntime, shape: &[i32], seed: u64) -> MlxArray {
    let key = runtime.random_key(seed).expect("random key");
    runtime
        .random_normal(shape, MlxDtype::BFloat16, 0.0, 0.25, &key)
        .expect("random bf16")
}

fn quantized_weight(
    runtime: &MlxRuntime,
    rows: i32,
    width: i32,
    group_size: i32,
    bits: i32,
    seed: u64,
) -> (MlxArray, MlxArray, MlxArray) {
    let float_weight = random_bf16(runtime, &[rows, width], seed);
    let (packed, scales, biases) = runtime
        .quantize_affine(&float_weight, group_size, bits)
        .expect("quantize");
    runtime
        .evaluate_arrays(&[&packed, &scales, &biases])
        .expect("eval quantized");
    (packed, scales, biases)
}

#[test]
#[file_serial]
fn should_concatenate_quantized_rows_with_64_row_alignment_and_reject_mismatches() {
    let runtime = initialize_test_runtime();
    let (packed_a, scales_a, biases_a) = quantized_weight(&runtime, 20, 128, 64, 4, 11);
    let (packed_b, scales_b, biases_b) = quantized_weight(&runtime, 4, 128, 64, 4, 12);
    let slice_a = QuantizedAffineSlice {
        packed_weight: &packed_a,
        scales: &scales_a,
        biases: &biases_a,
        group_size: 64,
        bits: 4,
    };
    let slice_b = QuantizedAffineSlice {
        packed_weight: &packed_b,
        scales: &scales_b,
        biases: &biases_b,
        group_size: 64,
        bits: 4,
    };

    let padded = concatenate_quantized_affine_rows(&runtime, &[slice_a, slice_b])
        .expect("concat succeeds")
        .expect("compatible slices concatenate");
    assert_eq!(padded.output_widths, vec![20, 4]);
    assert_eq!(padded.packed_weight.shape()[0], FUSED_OUTPUT_ROW_ALIGNMENT);
    assert!(padded.added_padding_bytes > 0);

    // Negative / boundary cases
    assert!(
        concatenate_quantized_affine_rows(&runtime, &[])
            .unwrap()
            .is_none()
    );
    assert!(
        concatenate_quantized_affine_rows(&runtime, &[slice_a])
            .unwrap()
            .is_none()
    );
    let (packed_q8, scales_q8, biases_q8) = quantized_weight(&runtime, 16, 128, 64, 8, 13);
    let slice_q8 = QuantizedAffineSlice {
        packed_weight: &packed_q8,
        scales: &scales_q8,
        biases: &biases_q8,
        group_size: 64,
        bits: 8,
    };
    assert!(
        concatenate_quantized_affine_rows(&runtime, &[slice_a, slice_q8])
            .unwrap()
            .is_none()
    );

    let (packed_g128, scales_g128, biases_g128) = quantized_weight(&runtime, 16, 128, 128, 4, 14);
    let slice_g128 = QuantizedAffineSlice {
        packed_weight: &packed_g128,
        scales: &scales_g128,
        biases: &biases_g128,
        group_size: 128,
        bits: 4,
    };
    assert!(
        concatenate_quantized_affine_rows(&runtime, &[slice_a, slice_g128])
            .unwrap()
            .is_none()
    );

    // Unquantized positive and negative cases
    let dense_a = random_bf16(&runtime, &[10, 64], 21);
    let dense_b = random_bf16(&runtime, &[6, 64], 22);
    let dense_wide = random_bf16(&runtime, &[6, 128], 23);
    let dense_f16 = runtime
        .astype(&dense_b, MlxDtype::Float16)
        .expect("cast fp16");
    let fused_dense = concatenate_unquantized_rows(&runtime, &[&dense_a, &dense_b])
        .expect("concat dense")
        .expect("matching unquantized matrices concatenate");
    assert_eq!(fused_dense.output_widths, vec![10, 6]);
    assert_eq!(fused_dense.weight.shape(), vec![16, 64]);
    assert_eq!(second_axis_of(&fused_dense.weight), 64);
    assert!(
        concatenate_unquantized_rows(&runtime, &[&dense_a])
            .unwrap()
            .is_none()
    );
    assert!(
        concatenate_unquantized_rows(&runtime, &[&dense_a, &dense_wide])
            .unwrap()
            .is_none()
    );
    assert!(
        concatenate_unquantized_rows(&runtime, &[&dense_a, &dense_f16])
            .unwrap()
            .is_none()
    );
}
