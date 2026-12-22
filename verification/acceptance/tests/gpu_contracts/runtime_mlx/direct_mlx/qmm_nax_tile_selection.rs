use runtime_integration::MlxRuntime;

use crate::common::runtime_test_support;
use mlx_bridge::{MlxArray, MlxDtype};

const GROUP_SIZE: i32 = 64;
const BITS: i32 = 4;

/// Attention projection shapes: (output_rows, input_columns).
const PROJECTION_SHAPES: [(usize, usize); 3] = [(8_192, 2_048), (4_096, 2_048), (2_048, 4_096)];
const TOKEN_COUNTS: [usize; 5] = [32, 33, 64, 65, 512];

#[test]
#[serial_test::serial]
#[ignore = "checks production transposed-prefill kernels against a dense reference on a real graphics processor"]
fn should_match_dense_matmul_across_production_prefill_tile_boundaries() {
    let runtime = runtime_test_support::runtime();

    for (output_rows, input_columns) in PROJECTION_SHAPES {
        let quantized_weights = build_quantized_weights(&runtime, output_rows, input_columns);
        let dequantized_weights = runtime
            .dequantize_affine(
                &quantized_weights.packed_words,
                &quantized_weights.scales,
                &quantized_weights.biases,
                GROUP_SIZE,
                BITS,
            )
            .expect("the reference weights should dequantize");
        let float32_reference_weights = runtime
            .astype(&dequantized_weights, MlxDtype::Float32)
            .expect("the reference weights should cast to float32");
        let transposed_reference_weights = runtime
            .transpose_axes(&float32_reference_weights, &[1, 0])
            .expect("the dense reference weights should transpose");

        for token_count in TOKEN_COUNTS {
            let activations = build_activations(&runtime, token_count, input_columns);
            let quantized_product =
                build_quantized_product(&runtime, &activations, &quantized_weights);
            let float32_reference_activations = runtime
                .astype(&activations, MlxDtype::Float32)
                .expect("the reference activations should cast to float32");
            let reference_product = runtime
                .matmul(
                    &float32_reference_activations,
                    &transposed_reference_weights,
                )
                .expect("the independent dense reference should build");
            let actual_values = materialize_output(&runtime, &quantized_product);
            let reference_values = materialize_output(&runtime, &reference_product);
            assert_eq!(
                quantized_product.shape(),
                vec![token_count as i32, output_rows as i32]
            );
            assert_eq!(actual_values.len(), reference_values.len());
            assert!(
                actual_values
                    .iter()
                    .chain(&reference_values)
                    .all(|product_element| product_element.is_finite())
            );
            let reference_magnitude = reference_values
                .iter()
                .fold(0.0f32, |largest, reference| largest.max(reference.abs()));
            let maximum_absolute_error = actual_values
                .iter()
                .zip(&reference_values)
                .fold(0.0f32, |largest, (actual, reference)| {
                    largest.max((actual - reference).abs())
                });
            let relative_error =
                maximum_absolute_error / reference_magnitude.max(f32::MIN_POSITIVE);
            assert!(
                relative_error < 1e-2,
                "production prefill diverged from dense matmul on shape ({output_rows},{input_columns}) tokens={token_count}: relative_error={relative_error}"
            );
        }
    }
}

use crate::common::runtime_test_support::QuantizedWeights;

fn build_quantized_weights(
    runtime: &MlxRuntime,
    output_rows: usize,
    input_columns: usize,
) -> QuantizedWeights {
    let words_per_row = input_columns * BITS as usize / 32;
    let groups_per_row = input_columns / GROUP_SIZE as usize;
    runtime_test_support::build_synthetic_quantized_weights(
        runtime,
        &[output_rows as i32, words_per_row as i32],
        &[output_rows as i32, groups_per_row as i32],
        0x9E37_79B9_7F4A_7C15,
    )
}

fn build_activations(runtime: &MlxRuntime, token_count: usize, input_columns: usize) -> MlxArray {
    runtime_test_support::build_deterministic_activations(
        runtime,
        &[token_count as i32, input_columns as i32],
        MlxDtype::Float16,
    )
}

fn build_quantized_product(
    runtime: &MlxRuntime,
    activations: &MlxArray,
    quantized_weights: &QuantizedWeights,
) -> MlxArray {
    runtime
        .quantized_matmul_affine(
            activations,
            &quantized_weights.packed_words,
            &quantized_weights.scales,
            &quantized_weights.biases,
            true,
            GROUP_SIZE,
            BITS,
        )
        .expect("the transposed affine quantized matmul should build")
}

fn materialize_output(runtime: &MlxRuntime, output: &MlxArray) -> Vec<f32> {
    let float32_output = runtime
        .astype(output, MlxDtype::Float32)
        .expect("the output should cast to float32");
    float32_output
        .to_vec_f32()
        .expect("the output should read back as float32")
}
