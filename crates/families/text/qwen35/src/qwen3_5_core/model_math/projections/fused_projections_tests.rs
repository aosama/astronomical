use std::rc::Rc;

use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::synthetic_weights_test_support::initialize_test_runtime as test_runtime;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use super::{concatenate_bound_projections, fuse_linear_attention_inputs};
use crate::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AffineWeights, Qwen3_5LinearAttentionWeights,
};
use crate::qwen3_5_core::model_math::dense_projection::{
    HadamardRotatedWeights, Qwen3_5DenseProjection, Qwen3_5ProjectionStorage,
};
use crate::qwen3_5_core::model_math::hadamard_rotation::HadamardRotation;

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

fn rotated_2bit_projection(
    runtime: &MlxRuntime,
    module_name: &str,
    output_rows: i32,
    input_width: i32,
    rotation: &Rc<HadamardRotation>,
    seed: u64,
) -> Qwen3_5DenseProjection {
    let key = runtime.random_key(seed).expect("key");
    let float_weight = runtime
        .random_normal(
            &[output_rows, input_width],
            MlxDtype::Float16,
            0.0,
            0.2,
            &key,
        )
        .expect("fp16 weight");
    let (packed_weight, quantization_scales, quantization_biases) = runtime
        .quantize_affine(&float_weight, 128, 2)
        .expect("quantize 2-bit");
    runtime
        .evaluate_arrays(&[&packed_weight, &quantization_scales, &quantization_biases])
        .expect("eval 2-bit");
    Qwen3_5DenseProjection {
        module_name: module_name.to_owned(),
        storage: Qwen3_5ProjectionStorage::HadamardRotated(HadamardRotatedWeights {
            weights: Qwen3_5AffineWeights::Quantized {
                packed_weight,
                quantization_scales,
                quantization_biases,
                quantization_group_size: 128,
                quantization_bits: 2,
            },
            rotation: Rc::clone(rotation),
        }),
    }
}

#[test]
#[file_serial]
fn should_concatenate_hadamard_rotated_projections_sharing_rotation_and_refuse_mismatched() {
    let runtime = test_runtime();
    let signs = vec![1_i8; 256];
    let shared_rotation =
        Rc::new(HadamardRotation::new(&runtime, 256, 128, &signs).expect("shared rotation"));
    let other_rotation =
        Rc::new(HadamardRotation::new(&runtime, 256, 128, &signs).expect("other rotation"));
    let gate = rotated_2bit_projection(&runtime, "mlp.gate", 64, 256, &shared_rotation, 701);
    let up = rotated_2bit_projection(&runtime, "mlp.up", 64, 256, &shared_rotation, 702);
    let different_rot =
        rotated_2bit_projection(&runtime, "mlp.other", 64, 256, &other_rotation, 703);
    let unrotated = quantized_projection(&runtime, "mlp.plain", 64, 256, 128, 2, 704);

    let (fused, widths, added_padding_bytes) =
        concatenate_bound_projections(&runtime, "mlp.gate+up", &[&gate, &up])
            .expect("concatenate rotated")
            .expect("shared-rotation 2-bit siblings should fuse");
    assert_eq!(widths, vec![64, 64]);
    assert_eq!(added_padding_bytes, 0);
    let Qwen3_5ProjectionStorage::HadamardRotated(fused_rotated) = &fused.storage else {
        panic!("expected HadamardRotated fused storage");
    };
    assert!(Rc::ptr_eq(&fused_rotated.rotation, &shared_rotation));

    // Negative: distinct Rc<HadamardRotation> instances and mixed rotated/bound refuse fusion.
    assert!(
        concatenate_bound_projections(&runtime, "mismatch_rot", &[&gate, &different_rot])
            .expect("distinct rotation")
            .is_none()
    );
    assert!(
        concatenate_bound_projections(&runtime, "mixed_rot", &[&gate, &unrotated])
            .expect("mixed rotated/bound")
            .is_none()
    );
}

#[test]
#[file_serial]
fn should_split_fuse_rotated_qkv_gate_and_unquantized_rates_for_linear_attention() {
    let runtime = test_runtime();
    let signs = vec![1_i8; 256];
    let rotation = Rc::new(HadamardRotation::new(&runtime, 256, 128, &signs).expect("rotation"));
    let zeros_f16 = runtime.zeros(&[16], MlxDtype::Float16).expect("zeros");
    let conv_weight = runtime.zeros(&[64, 4, 1], MlxDtype::Float16).expect("conv");
    let mut linear = Qwen3_5LinearAttentionWeights {
        input_queries_keys_values_projection: rotated_2bit_projection(
            &runtime,
            "lin.in_proj_qkv",
            64,
            256,
            &rotation,
            801,
        ),
        output_gate_projection: rotated_2bit_projection(
            &runtime,
            "lin.in_proj_z",
            64,
            256,
            &rotation,
            802,
        ),
        update_rate_projection: unquantized_projection(&runtime, "lin.in_proj_b", 16, 256, 803),
        decay_interval_projection: unquantized_projection(&runtime, "lin.in_proj_a", 16, 256, 804),
        convolution_weight: conv_weight,
        decay_interval_bias: zeros_f16.retain().expect("bias"),
        decay_rate_logarithm: zeros_f16.retain().expect("log"),
        normalization_weight: zeros_f16,
        output_projection: rotated_2bit_projection(
            &runtime,
            "lin.out_proj",
            64,
            256,
            &rotation,
            805,
        ),
        fused_input_projections: None,
    };

    let added_bytes = fuse_linear_attention_inputs(&runtime, &mut linear)
        .expect("split linear fusion")
        .expect("rotated qkv+z and unquantized b+a should split-fuse");
    assert_eq!(added_bytes, 0);
    assert!(matches!(
        linear.input_queries_keys_values_projection.storage,
        Qwen3_5ProjectionStorage::FusedIntoParent
    ));
    assert!(matches!(
        linear.output_gate_projection.storage,
        Qwen3_5ProjectionStorage::FusedIntoParent
    ));
    assert!(matches!(
        linear.update_rate_projection.storage,
        Qwen3_5ProjectionStorage::FusedIntoParent
    ));
    assert!(matches!(
        linear.decay_interval_projection.storage,
        Qwen3_5ProjectionStorage::FusedIntoParent
    ));
    let fused = linear
        .fused_input_projections
        .as_ref()
        .expect("fused_input_projections set");
    assert_eq!(
        (
            fused.qkv_width,
            fused.output_gate_width,
            fused.update_rate_width,
            fused.decay_interval_width,
        ),
        (64, 64, 16, 16)
    );
    assert!(matches!(
        fused.combined.storage,
        Qwen3_5ProjectionStorage::HadamardRotated(_)
    ));
    let combined_rates = fused
        .combined_rates
        .as_ref()
        .expect("combined_rates populated for split fusion");
    assert!(matches!(
        combined_rates.storage,
        Qwen3_5ProjectionStorage::Bound(Qwen3_5AffineWeights::Unquantized { .. })
    ));

    // Negative: when the rate pair cannot fuse (mixed quantized and unquantized),
    // split fusion declines cleanly and leaves all four projections intact.
    let zeros_f16_neg = runtime.zeros(&[16], MlxDtype::Float16).expect("zeros");
    let conv_weight_neg = runtime.zeros(&[64, 4, 1], MlxDtype::Float16).expect("conv");
    let mut mixed_rates_linear = Qwen3_5LinearAttentionWeights {
        input_queries_keys_values_projection: rotated_2bit_projection(
            &runtime,
            "lin.in_proj_qkv",
            64,
            256,
            &rotation,
            811,
        ),
        output_gate_projection: rotated_2bit_projection(
            &runtime,
            "lin.in_proj_z",
            64,
            256,
            &rotation,
            812,
        ),
        update_rate_projection: unquantized_projection(&runtime, "lin.in_proj_b", 16, 256, 813),
        decay_interval_projection: quantized_projection(
            &runtime,
            "lin.in_proj_a",
            16,
            256,
            128,
            2,
            814,
        ),
        convolution_weight: conv_weight_neg,
        decay_interval_bias: zeros_f16_neg.retain().expect("bias"),
        decay_rate_logarithm: zeros_f16_neg.retain().expect("log"),
        normalization_weight: zeros_f16_neg,
        output_projection: rotated_2bit_projection(
            &runtime,
            "lin.out_proj",
            64,
            256,
            &rotation,
            815,
        ),
        fused_input_projections: None,
    };
    assert!(
        fuse_linear_attention_inputs(&runtime, &mut mixed_rates_linear)
            .expect("mixed rate pair declines without error")
            .is_none()
    );
    assert!(mixed_rates_linear.fused_input_projections.is_none());
    assert!(matches!(
        mixed_rates_linear
            .input_queries_keys_values_projection
            .storage,
        Qwen3_5ProjectionStorage::HadamardRotated(_)
    ));
}
