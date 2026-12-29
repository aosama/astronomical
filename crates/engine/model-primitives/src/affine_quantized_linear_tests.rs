//! Contracts for the shared 4-bit projection: binding refuses any other
//! packing, projection matches the dense form, and an embedding gathers only
//! the rows it needs. Values come from the Romeo and Juliet fixture.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use crate::synthetic_weights_test_support::{
    float32_values, initialize_test_runtime, wide_shakespeare_values,
};

use super::{
    AFFINE_QUANTIZATION_BITS, AFFINE_QUANTIZATION_GROUP_SIZE, AffineQuantizedLinear,
    AffineQuantizedLinearError,
};

const OUTPUT_WIDTH: usize = 32;
const INPUT_WIDTH: usize = 128;

/// Metal's quantized matmul dequantizes the weights to BF16, as the dense
/// reference does, so both paths round to BF16 once.
#[cfg(target_os = "macos")]
const PACKED_TO_DENSE_ROUNDING_BOUND: f32 = 0.5;
/// MLX's CPU quantized matmul keeps the dequantized weights in fp32 and never
/// rounds them, so it differs from the BF16-rounded dense reference by that
/// reference's own weight rounding: measured at 0.625 (five BF16 steps near
/// 29) in 2 of 96 outputs.
#[cfg(not(target_os = "macos"))]
const PACKED_TO_DENSE_ROUNDING_BOUND: f32 = 1.0;

/// BF16 values in about [-1.5, 1.5] drawn from the play's bytes.
fn shakespeare_bf16(runtime: &MlxRuntime, shape: &[i32], byte_offset: usize) -> MlxArray {
    let element_count = shape.iter().product::<i32>() as usize;
    let float32_tensor = runtime
        .array_from_f32(&wide_shakespeare_values(element_count, byte_offset), shape)
        .expect("the fixture values should upload");
    runtime
        .astype(&float32_tensor, MlxDtype::BFloat16)
        .expect("the fixture values should convert to BF16")
}

fn packed_projection(runtime: &MlxRuntime) -> ([MlxArray; 3], MlxArray) {
    let dense_weight = shakespeare_bf16(runtime, &[OUTPUT_WIDTH as i32, INPUT_WIDTH as i32], 0);
    let (packed_weight, scales, biases) = runtime
        .quantize_affine(
            &dense_weight,
            AFFINE_QUANTIZATION_GROUP_SIZE as i32,
            AFFINE_QUANTIZATION_BITS,
        )
        .expect("the fixture weight should quantize");
    let dequantized_weight = runtime
        .dequantize_affine(
            &packed_weight,
            &scales,
            &biases,
            AFFINE_QUANTIZATION_GROUP_SIZE as i32,
            AFFINE_QUANTIZATION_BITS,
        )
        .expect("the packed weight should dequantize");
    ([packed_weight, scales, biases], dequantized_weight)
}

#[test]
#[file_serial]
fn should_project_and_gather_packed_weights_and_reject_mismatched_shapes_or_activations() {
    let runtime = initialize_test_runtime();
    let (packed_tensors, dequantized_weight) = packed_projection(&runtime);
    let projection =
        AffineQuantizedLinear::bind("proj_out", packed_tensors, INPUT_WIDTH, OUTPUT_WIDTH)
            .expect("a correctly packed projection should bind");

    let activations = shakespeare_bf16(&runtime, &[1, 3, INPUT_WIDTH as i32], 4_096);
    let packed_output = projection
        .forward(&runtime, &activations)
        .expect("the packed projection should run");
    let transposed_weight = runtime
        .transpose_axes(&dequantized_weight, &[1, 0])
        .expect("the dense weight should transpose");
    let dense_output = runtime
        .matmul(&activations, &transposed_weight)
        .expect("the dense projection should run");
    assert_eq!(packed_output.shape(), vec![1, 3, OUTPUT_WIDTH as i32]);
    let largest_difference = float32_values(&runtime, &packed_output)
        .iter()
        .zip(float32_values(&runtime, &dense_output))
        .map(|(packed_element, dense_element)| (packed_element - dense_element).abs())
        .fold(0.0_f32, f32::max);
    assert!(largest_difference < PACKED_TO_DENSE_ROUNDING_BOUND);

    let row_ids = MlxArray::from_u32(&[31, 0, 7], &[3]).expect("the row ids should upload");
    let gathered_rows = projection
        .gather_dequantized_rows(&runtime, &row_ids)
        .expect("the rows should gather");
    let reference_rows = runtime
        .take_axis(&dequantized_weight, &row_ids, 0)
        .expect("the reference rows should gather");
    assert_eq!(gathered_rows.shape(), vec![3, INPUT_WIDTH as i32]);
    assert_eq!(
        float32_values(&runtime, &gathered_rows),
        float32_values(&runtime, &reference_rows)
    );

    for invalid_activations in [
        shakespeare_bf16(&runtime, &[1, 3, 64], 0),
        shakespeare_bf16(&runtime, &[INPUT_WIDTH as i32], 0),
    ] {
        assert!(matches!(
            projection.forward(&runtime, &invalid_activations),
            Err(AffineQuantizedLinearError::InputWidth { .. })
        ));
    }

    let (mismatched_tensors, _) = packed_projection(&runtime);
    assert!(matches!(
        AffineQuantizedLinear::bind("proj_out", mismatched_tensors, INPUT_WIDTH * 2, OUTPUT_WIDTH),
        Err(AffineQuantizedLinearError::TensorShape { tensor_name, .. })
            if tensor_name == "proj_out.weight"
    ));
}
