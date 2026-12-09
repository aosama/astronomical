use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::synthetic_weights_test_support::initialize_test_runtime as test_runtime;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use super::concatenate_bound_projections;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_core::model_math::dense_projection::{
    Qwen3_5DenseProjection, Qwen3_5ProjectionStorage,
};

fn project_bound(
    runtime: &MlxRuntime,
    activation: &MlxArray,
    projection: &Qwen3_5DenseProjection,
) -> MlxArray {
    match projection.bound().expect("bound projection") {
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_group_size,
            quantization_bits,
        } => runtime
            .quantized_matmul_affine_on_platform(
                activation,
                packed_weight,
                quantization_scales,
                quantization_biases,
                true,
                *quantization_group_size,
                *quantization_bits,
            )
            .expect("quantized matmul"),
        Qwen3_5AffineWeights::Unquantized { weight } => {
            let transposed = runtime.swapaxes(weight, -1, -2).expect("transpose weight");
            runtime
                .matmul(activation, &transposed)
                .expect("unquantized matmul")
        }
        Qwen3_5AffineWeights::Jangtq2Codebook { .. } => panic!("unexpected codebook"),
    }
}

fn to_f32_vec(runtime: &MlxRuntime, array: &MlxArray) -> Vec<f32> {
    runtime
        .astype(array, MlxDtype::Float32)
        .expect("cast to float32")
        .to_vec_f32()
        .expect("read float32 values")
}

fn random_bf16_weight(
    runtime: &MlxRuntime,
    output_rows: i32,
    input_width: i32,
    seed: u64,
) -> MlxArray {
    let key = runtime.random_key(seed).expect("random key");
    runtime
        .random_normal(
            &[output_rows, input_width],
            MlxDtype::BFloat16,
            0.0,
            0.2,
            &key,
        )
        .expect("random weight")
}

fn quantized_projection(
    runtime: &MlxRuntime,
    module_name: &str,
    output_rows: i32,
    input_width: i32,
    group_size: i32,
    bits: i32,
    seed: u64,
) -> Qwen3_5DenseProjection {
    let float_weight = random_bf16_weight(runtime, output_rows, input_width, seed);
    let (packed_weight, quantization_scales, quantization_biases) = runtime
        .quantize_affine(&float_weight, group_size, bits)
        .expect("quantize");
    runtime
        .evaluate_arrays(&[&packed_weight, &quantization_scales, &quantization_biases])
        .expect("evaluate quantized arrays");
    Qwen3_5DenseProjection::named(
        module_name,
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_group_size: group_size,
            quantization_bits: bits,
        },
    )
}

fn unquantized_projection(
    runtime: &MlxRuntime,
    module_name: &str,
    output_rows: i32,
    input_width: i32,
    seed: u64,
) -> Qwen3_5DenseProjection {
    let weight = random_bf16_weight(runtime, output_rows, input_width, seed);
    runtime
        .evaluate_arrays(&[&weight])
        .expect("evaluate weight");
    Qwen3_5DenseProjection::named(module_name, Qwen3_5AffineWeights::Unquantized { weight })
}

#[allow(clippy::too_many_arguments)]
fn assert_fused_matches_separate_projections(
    runtime: &MlxRuntime,
    fused: &Qwen3_5DenseProjection,
    first: &Qwen3_5DenseProjection,
    second: &Qwen3_5DenseProjection,
    first_width: i32,
    second_width: i32,
    tokens: i32,
    input_width: i32,
    seed: u64,
) {
    let input_key = runtime.random_key(seed).expect("input key");
    let activation = runtime
        .random_normal(
            &[1, tokens, input_width],
            MlxDtype::BFloat16,
            0.0,
            1.0,
            &input_key,
        )
        .expect("activation");
    let fused_output = project_bound(runtime, &activation, fused);
    let expected_first = project_bound(runtime, &activation, first);
    let expected_second = project_bound(runtime, &activation, second);
    let sliced_first = runtime
        .slice(
            &fused_output,
            &[0, 0, 0],
            &[1, tokens, first_width],
            &[1, 1, 1],
        )
        .expect("slice first");
    let sliced_second = runtime
        .slice(
            &fused_output,
            &[0, 0, first_width],
            &[1, tokens, first_width + second_width],
            &[1, 1, 1],
        )
        .expect("slice second");
    assert_eq!(
        to_f32_vec(runtime, &sliced_first),
        to_f32_vec(runtime, &expected_first)
    );
    assert_eq!(
        to_f32_vec(runtime, &sliced_second),
        to_f32_vec(runtime, &expected_second)
    );
}

#[test]
#[file_serial]
fn should_concatenate_quantized_projections_with_64_row_alignment_and_match_separate_matmuls() {
    let runtime = test_runtime();
    let first = quantized_projection(&runtime, "proj.first", 20, 128, 64, 4, 101);
    let second = quantized_projection(&runtime, "proj.second", 4, 128, 64, 4, 102);

    let (fused, widths, added_padding_bytes) =
        concatenate_bound_projections(&runtime, "proj.fused", &[&first, &second])
            .expect("concatenate")
            .expect("quantized sibling projections should fuse");

    assert_eq!(widths, vec![20, 4]);
    assert!(added_padding_bytes > 0, "24 rows should zero-pad to 64");
    let Qwen3_5AffineWeights::Quantized { packed_weight, .. } = fused.bound().expect("bound")
    else {
        panic!("expected quantized fused projection");
    };
    assert_eq!(packed_weight.shape()[0], 64);
    assert_fused_matches_separate_projections(
        &runtime, &fused, &first, &second, 20, 4, 3, 128, 103,
    );
}

#[test]
#[file_serial]
fn should_add_zero_padding_bytes_when_quantized_row_sum_is_a_multiple_of_64() {
    let runtime = test_runtime();
    let first = quantized_projection(&runtime, "proj.a", 32, 128, 64, 4, 201);
    let second = quantized_projection(&runtime, "proj.b", 32, 128, 64, 4, 202);

    let (fused, widths, added_padding_bytes) =
        concatenate_bound_projections(&runtime, "proj.ab", &[&first, &second])
            .expect("concatenate")
            .expect("aligned sibling projections should fuse");

    assert_eq!(widths, vec![32, 32]);
    assert_eq!(added_padding_bytes, 0);
    let Qwen3_5AffineWeights::Quantized { packed_weight, .. } = fused.bound().expect("bound")
    else {
        panic!("expected quantized fused projection");
    };
    assert_eq!(packed_weight.shape()[0], 64);
}

#[test]
#[file_serial]
fn should_concatenate_unquantized_projections_without_padding_and_match_separate_matmuls() {
    let runtime = test_runtime();
    let first = unquantized_projection(&runtime, "dense.a", 10, 64, 301);
    let second = unquantized_projection(&runtime, "dense.b", 6, 64, 302);

    let (fused, widths, added_padding_bytes) =
        concatenate_bound_projections(&runtime, "dense.ab", &[&first, &second])
            .expect("concatenate")
            .expect("unquantized sibling projections should fuse");

    assert_eq!(widths, vec![10, 6]);
    assert_eq!(added_padding_bytes, 0);
    assert_fused_matches_separate_projections(&runtime, &fused, &first, &second, 10, 6, 2, 64, 303);
}

#[test]
#[file_serial]
fn should_refuse_concatenation_with_fewer_than_two_or_already_fused_projections() {
    let runtime = test_runtime();
    let single = quantized_projection(&runtime, "proj.single", 16, 128, 64, 4, 401);
    let already_fused = Qwen3_5DenseProjection {
        module_name: "proj.consumed".to_owned(),
        storage: Qwen3_5ProjectionStorage::FusedIntoParent,
    };

    assert!(
        concatenate_bound_projections(&runtime, "empty", &[])
            .expect("empty")
            .is_none()
    );
    assert!(
        concatenate_bound_projections(&runtime, "single", &[&single])
            .expect("single")
            .is_none()
    );
    assert!(
        concatenate_bound_projections(&runtime, "with_fused", &[&single, &already_fused])
            .expect("with fused")
            .is_none()
    );
}

#[test]
#[file_serial]
fn should_refuse_concatenation_when_quantization_parameters_or_widths_differ() {
    let runtime = test_runtime();
    let q4_g64_w128 = quantized_projection(&runtime, "proj.q4", 16, 128, 64, 4, 501);
    let q8_g64_w128 = quantized_projection(&runtime, "proj.q8", 16, 128, 64, 8, 502);
    let q4_g128_w128 = quantized_projection(&runtime, "proj.g128", 16, 128, 128, 4, 503);
    let q4_g64_w256 = quantized_projection(&runtime, "proj.w256", 16, 256, 64, 4, 504);
    let unquantized_w128 = unquantized_projection(&runtime, "proj.bf16", 16, 128, 505);

    assert!(
        concatenate_bound_projections(&runtime, "bits", &[&q4_g64_w128, &q8_g64_w128])
            .expect("bits")
            .is_none()
    );
    assert!(
        concatenate_bound_projections(&runtime, "group", &[&q4_g64_w128, &q4_g128_w128])
            .expect("group")
            .is_none()
    );
    assert!(
        concatenate_bound_projections(&runtime, "width", &[&q4_g64_w128, &q4_g64_w256])
            .expect("width")
            .is_none()
    );
    assert!(
        concatenate_bound_projections(&runtime, "mixed", &[&q4_g64_w128, &unquantized_w128])
            .expect("mixed")
            .is_none()
    );
}

#[test]
#[file_serial]
fn should_fuse_four_way_full_attention_qkv_and_indexer_with_zero_padding_and_bit_exact_slices() {
    let runtime = test_runtime();
    let q_proj = quantized_projection(&runtime, "attn.q_proj", 128, 128, 64, 8, 601);
    let k_proj = quantized_projection(&runtime, "attn.k_proj", 64, 128, 64, 8, 602);
    let v_proj = quantized_projection(&runtime, "attn.v_proj", 64, 128, 64, 8, 603);
    let index_qk =
        quantized_projection(&runtime, "attn.indexer.index_qk_proj", 64, 128, 64, 8, 604);

    let (fused, widths, added_padding_bytes) = concatenate_bound_projections(
        &runtime,
        "attn.q+k+v+index_qk",
        &[&q_proj, &k_proj, &v_proj, &index_qk],
    )
    .expect("concatenate 4-way")
    .expect("4-way quantized QKV + indexer should fuse");
    assert_eq!(widths, vec![128, 64, 64, 64]);
    assert_eq!(added_padding_bytes, 0);

    let key = runtime.random_key(605).expect("key");
    let activation = runtime
        .random_normal(&[1, 3, 128], MlxDtype::BFloat16, 0.0, 1.0, &key)
        .expect("activation");
    let combined = project_bound(&runtime, &activation, &fused);
    let expected_indexer = project_bound(&runtime, &activation, &index_qk);
    let sliced_indexer = runtime
        .slice(&combined, &[0, 0, 256], &[1, 3, 320], &[1, 1, 1])
        .expect("slice indexer");
    assert_eq!(
        to_f32_vec(&runtime, &sliced_indexer),
        to_f32_vec(&runtime, &expected_indexer)
    );
}
