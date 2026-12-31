use std::rc::Rc;

use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::synthetic_weights_test_support::initialize_test_runtime as test_runtime;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use super::{concatenate_bound_projections, fuse_linear_attention_inputs};
use crate::model_math::decoder_layer_weights::{
    Qwen3_5AffineWeights, Qwen3_5LinearAttentionWeights,
};
use crate::model_math::dense_projection::{
    HadamardRotatedWeights, Qwen3_5DenseProjection, Qwen3_5ProjectionStorage,
};
use crate::model_math::hadamard_rotation::HadamardRotation;

pub(in crate::model_math::projections) fn project_bound(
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
    }
}

pub(in crate::model_math::projections) fn to_f32_vec(
    runtime: &MlxRuntime,
    array: &MlxArray,
) -> Vec<f32> {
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

pub(in crate::model_math::projections) fn quantized_projection(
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

fn assert_bound_projection_concatenation_and_4way_qkv(runtime: &MlxRuntime) {
    let padded_first = quantized_projection(runtime, "proj.first", 20, 128, 64, 4, 101);
    let padded_second = quantized_projection(runtime, "proj.second", 4, 128, 64, 4, 102);
    let (padded_fused, padded_widths, added_padding_bytes) =
        concatenate_bound_projections(runtime, "proj.fused", &[&padded_first, &padded_second])
            .expect("concatenate")
            .expect("quantized sibling projections should fuse");
    assert_eq!(padded_widths, vec![20, 4]);
    assert!(added_padding_bytes > 0, "24 rows should zero-pad to 64");
    let Qwen3_5AffineWeights::Quantized { packed_weight, .. } = padded_fused.bound().unwrap()
    else {
        panic!("expected quantized fused projection");
    };
    assert_eq!(packed_weight.shape()[0], 64);
    assert_fused_matches_separate_projections(
        runtime,
        &padded_fused,
        &padded_first,
        &padded_second,
        20,
        4,
        3,
        128,
        103,
    );

    let aligned_a = quantized_projection(runtime, "proj.a", 32, 128, 64, 4, 201);
    let aligned_b = quantized_projection(runtime, "proj.b", 32, 128, 64, 4, 202);
    let (_, aligned_widths, aligned_padding) =
        concatenate_bound_projections(runtime, "proj.ab", &[&aligned_a, &aligned_b])
            .expect("concatenate")
            .expect("aligned sibling projections should fuse");
    assert_eq!((aligned_widths, aligned_padding), (vec![32, 32], 0));

    let dense_a = unquantized_projection(runtime, "dense.a", 10, 64, 301);
    let dense_b = unquantized_projection(runtime, "dense.b", 6, 64, 302);
    let (dense_fused, dense_widths, dense_padding) =
        concatenate_bound_projections(runtime, "dense.ab", &[&dense_a, &dense_b])
            .expect("concatenate")
            .expect("unquantized sibling projections should fuse");
    assert_eq!((dense_widths, dense_padding), (vec![10, 6], 0));
    assert_fused_matches_separate_projections(
        runtime,
        &dense_fused,
        &dense_a,
        &dense_b,
        10,
        6,
        2,
        64,
        303,
    );

    let q_proj = quantized_projection(runtime, "attn.q_proj", 128, 128, 64, 8, 601);
    let k_proj = quantized_projection(runtime, "attn.k_proj", 64, 128, 64, 8, 602);
    let v_proj = quantized_projection(runtime, "attn.v_proj", 64, 128, 64, 8, 603);
    let index_qk = quantized_projection(runtime, "attn.indexer.index_qk_proj", 64, 128, 64, 8, 604);
    let (four_way, four_widths, four_padding) = concatenate_bound_projections(
        runtime,
        "attn.q+k+v+index_qk",
        &[&q_proj, &k_proj, &v_proj, &index_qk],
    )
    .expect("concatenate 4-way")
    .expect("4-way quantized QKV + indexer should fuse");
    assert_eq!((four_widths, four_padding), (vec![128, 64, 64, 64], 0));
    let key = runtime.random_key(605).expect("key");
    let activation = runtime
        .random_normal(&[1, 3, 128], MlxDtype::BFloat16, 0.0, 1.0, &key)
        .expect("activation");
    let combined = project_bound(runtime, &activation, &four_way);
    let sliced_indexer = runtime
        .slice(&combined, &[0, 0, 256], &[1, 3, 320], &[1, 1, 1])
        .expect("slice indexer");
    assert_eq!(
        to_f32_vec(runtime, &sliced_indexer),
        to_f32_vec(runtime, &project_bound(runtime, &activation, &index_qk))
    );
}

fn assert_bound_concatenation_refusals(runtime: &MlxRuntime) {
    let q4_g64_w128 = quantized_projection(runtime, "proj.q4", 16, 128, 64, 4, 501);
    let q8_g64_w128 = quantized_projection(runtime, "proj.q8", 16, 128, 64, 8, 502);
    let q4_g128_w128 = quantized_projection(runtime, "proj.g128", 16, 128, 128, 4, 503);
    let q4_g64_w256 = quantized_projection(runtime, "proj.w256", 16, 256, 64, 4, 504);
    let unquantized_w128 = unquantized_projection(runtime, "proj.bf16", 16, 128, 505);
    let already_fused = Qwen3_5DenseProjection {
        module_name: "proj.consumed".to_owned(),
        storage: Qwen3_5ProjectionStorage::FusedIntoParent,
    };

    assert!(
        concatenate_bound_projections(runtime, "empty", &[])
            .unwrap()
            .is_none()
    );
    assert!(
        concatenate_bound_projections(runtime, "single", &[&q4_g64_w128])
            .unwrap()
            .is_none()
    );
    for incompatible in [
        &already_fused,
        &q8_g64_w128,
        &q4_g128_w128,
        &q4_g64_w256,
        &unquantized_w128,
    ] {
        assert!(
            concatenate_bound_projections(runtime, "refused", &[&q4_g64_w128, incompatible])
                .unwrap()
                .is_none()
        );
    }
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

fn assert_hadamard_rotated_concatenation_and_refusals(
    runtime: &MlxRuntime,
    shared_rotation: &Rc<HadamardRotation>,
) {
    let signs = vec![1_i8; 256];
    let other_rotation =
        Rc::new(HadamardRotation::new(runtime, 256, 128, &signs).expect("other rotation"));
    let gate = rotated_2bit_projection(runtime, "mlp.gate", 64, 256, shared_rotation, 701);
    let up = rotated_2bit_projection(runtime, "mlp.up", 64, 256, shared_rotation, 702);
    let different_rot =
        rotated_2bit_projection(runtime, "mlp.other", 64, 256, &other_rotation, 703);
    let unrotated = quantized_projection(runtime, "mlp.plain", 64, 256, 128, 2, 704);

    let (fused, widths, added_padding_bytes) =
        concatenate_bound_projections(runtime, "mlp.gate+up", &[&gate, &up])
            .expect("concatenate rotated")
            .expect("shared-rotation 2-bit siblings should fuse");
    assert_eq!((widths, added_padding_bytes), (vec![64, 64], 0));
    let Qwen3_5ProjectionStorage::HadamardRotated(fused_rotated) = &fused.storage else {
        panic!("expected HadamardRotated fused storage");
    };
    assert!(Rc::ptr_eq(&fused_rotated.rotation, shared_rotation));

    assert!(
        concatenate_bound_projections(runtime, "mismatch_rot", &[&gate, &different_rot])
            .unwrap()
            .is_none()
    );
    assert!(
        concatenate_bound_projections(runtime, "mixed_rot", &[&gate, &unrotated])
            .unwrap()
            .is_none()
    );
}

fn build_linear_attention_fixture(
    runtime: &MlxRuntime,
    rotation: &Rc<HadamardRotation>,
    decay_projection: Qwen3_5DenseProjection,
    seed_base: u64,
) -> Qwen3_5LinearAttentionWeights {
    let zeros_f16 = runtime.zeros(&[16], MlxDtype::Float16).expect("zeros");
    let conv_weight = runtime.zeros(&[64, 4, 1], MlxDtype::Float16).expect("conv");
    Qwen3_5LinearAttentionWeights {
        input_queries_keys_values_projection: rotated_2bit_projection(
            runtime,
            "lin.in_proj_qkv",
            64,
            256,
            rotation,
            seed_base,
        ),
        output_gate_projection: rotated_2bit_projection(
            runtime,
            "lin.in_proj_z",
            64,
            256,
            rotation,
            seed_base + 1,
        ),
        update_rate_projection: unquantized_projection(
            runtime,
            "lin.in_proj_b",
            16,
            256,
            seed_base + 2,
        ),
        decay_interval_projection: decay_projection,
        convolution_weight: conv_weight,
        decay_interval_bias: zeros_f16.retain().expect("bias"),
        decay_rate_logarithm: zeros_f16.retain().expect("log"),
        normalization_weight: zeros_f16,
        output_projection: rotated_2bit_projection(
            runtime,
            "lin.out_proj",
            64,
            256,
            rotation,
            seed_base + 4,
        ),
        fused_input_projections: None,
    }
}

fn assert_split_linear_attention_fusion_and_refusal(
    runtime: &MlxRuntime,
    rotation: &Rc<HadamardRotation>,
) {
    let mut linear = build_linear_attention_fixture(
        runtime,
        rotation,
        unquantized_projection(runtime, "lin.in_proj_a", 16, 256, 804),
        801,
    );
    let added_bytes = fuse_linear_attention_inputs(runtime, &mut linear)
        .expect("split linear fusion")
        .expect("rotated qkv+z and unquantized b+a should split-fuse");
    assert_eq!(added_bytes, 0);
    assert!(matches!(
        linear.input_queries_keys_values_projection.storage,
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
    assert!(matches!(
        fused
            .combined_rates
            .as_ref()
            .expect("combined_rates")
            .storage,
        Qwen3_5ProjectionStorage::Bound(Qwen3_5AffineWeights::Unquantized { .. })
    ));

    let mut mixed_rates_linear = build_linear_attention_fixture(
        runtime,
        rotation,
        quantized_projection(runtime, "lin.in_proj_a", 16, 256, 128, 2, 814),
        811,
    );
    assert!(
        fuse_linear_attention_inputs(runtime, &mut mixed_rates_linear)
            .expect("mixed rate pair declines without error")
            .is_none()
    );
    assert!(mixed_rates_linear.fused_input_projections.is_none());
}

#[test]
#[file_serial]
fn should_fuse_compatible_bound_rotated_and_split_projections_and_refuse_mismatches() {
    let runtime = test_runtime();
    assert_bound_projection_concatenation_and_4way_qkv(&runtime);
    assert_bound_concatenation_refusals(&runtime);

    let signs = vec![1_i8; 256];
    let shared_rotation =
        Rc::new(HadamardRotation::new(&runtime, 256, 128, &signs).expect("shared rotation"));
    assert_hadamard_rotated_concatenation_and_refusals(&runtime, &shared_rotation);
    assert_split_linear_attention_fusion_and_refusal(&runtime, &shared_rotation);
    assert_all_four_linear_fusion_row_order_and_zero_copy_slice(&runtime);
}

fn build_all_four_linear_test_fixture(
    runtime: &MlxRuntime,
) -> (Qwen3_5LinearAttentionWeights, MlxArray, [Vec<f32>; 4]) {
    let qkv = quantized_projection(runtime, "lin.in_proj_qkv", 128, 128, 64, 8, 901);
    let gate = quantized_projection(runtime, "lin.in_proj_z", 64, 128, 64, 8, 902);
    let rate_b = quantized_projection(runtime, "lin.in_proj_b", 32, 128, 64, 8, 903);
    let rate_a = quantized_projection(runtime, "lin.in_proj_a", 32, 128, 64, 8, 904);
    let input_key = runtime.random_key(910).expect("key");
    let activation = runtime
        .random_normal(&[1, 4, 128], MlxDtype::BFloat16, 0.0, 1.0, &input_key)
        .expect("activation");
    let expected = [
        to_f32_vec(runtime, &project_bound(runtime, &activation, &qkv)),
        to_f32_vec(runtime, &project_bound(runtime, &activation, &rate_b)),
        to_f32_vec(runtime, &project_bound(runtime, &activation, &rate_a)),
        to_f32_vec(runtime, &project_bound(runtime, &activation, &gate)),
    ];
    let zeros_f16 = runtime.zeros(&[32], MlxDtype::Float16).expect("zeros");
    let conv_weight = runtime
        .zeros(&[128, 4, 1], MlxDtype::Float16)
        .expect("conv");
    let linear = Qwen3_5LinearAttentionWeights {
        input_queries_keys_values_projection: qkv,
        output_gate_projection: gate,
        update_rate_projection: rate_b,
        decay_interval_projection: rate_a,
        convolution_weight: conv_weight,
        decay_interval_bias: zeros_f16.retain().expect("bias"),
        decay_rate_logarithm: zeros_f16.retain().expect("log"),
        normalization_weight: zeros_f16,
        output_projection: quantized_projection(runtime, "lin.out_proj", 128, 128, 64, 8, 905),
        fused_input_projections: None,
    };
    (linear, activation, expected)
}

fn assert_all_four_linear_fusion_row_order_and_zero_copy_slice(runtime: &MlxRuntime) {
    let (mut linear, activation, [expected_qkv, expected_b, expected_a, expected_z]) =
        build_all_four_linear_test_fixture(runtime);
    let added_bytes = fuse_linear_attention_inputs(runtime, &mut linear)
        .expect("all-four linear fusion")
        .expect("matching 8-bit linear projections should fuse");
    assert_eq!(added_bytes, 0);
    let fused = linear.fused_input_projections.as_ref().expect("fused");
    assert!(fused.is_all_four_combined());
    assert_eq!(fused.qkv_and_rates_width(), 192);
    assert_eq!(fused.update_rate_row_offset(), 128);
    assert_eq!(fused.decay_interval_row_offset(), 160);
    assert_eq!(fused.output_gate_row_offset(), 192);

    // Zero-copy [0..qkv+b+a] row view matches qkv, b, and a bit-for-bit.
    let qkv_and_rates_view = fused
        .combined
        .slice_bound_output_rows(runtime, 0, fused.qkv_and_rates_width())
        .expect("slice view")
        .expect("valid contiguous view");
    let sliced_out = project_bound(runtime, &activation, &qkv_and_rates_view);
    for (start, end, expected) in [
        (0, 128, &expected_qkv),
        (128, 160, &expected_b),
        (160, 192, &expected_a),
    ] {
        let got = runtime
            .slice(&sliced_out, &[0, 0, start], &[1, 4, end], &[1, 1, 1])
            .unwrap();
        assert_eq!(&to_f32_vec(runtime, &got), expected);
    }

    // Zero-copy [output_gate_row_offset..end] matches in_proj_z bit-for-bit.
    let gate_view = fused
        .combined
        .slice_bound_output_rows(
            runtime,
            fused.output_gate_row_offset(),
            fused.output_gate_width,
        )
        .expect("slice gate")
        .expect("valid gate view");
    assert_eq!(
        to_f32_vec(runtime, &project_bound(runtime, &activation, &gate_view)),
        expected_z
    );

    // Negative / out-of-bounds views return None cleanly.
    for (start, count) in [(-1, 16), (0, 0), (250, 16)] {
        assert!(
            fused
                .combined
                .slice_bound_output_rows(runtime, start, count)
                .unwrap()
                .is_none()
        );
    }
}
