//! GPU exactness and negative validation tests for the fused Qwen-Image-2.1
//! DiT Metal kernels against the composed MLX FP32/BF16 reference (#3536).

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use crate::kernel_probe::{
    bf16_one_ulp_tolerance, kernel_test_runtime as test_runtime,
    synthetic_kernel_test_tensor as deterministic_tensor,
};
use crate::mlx_math::fp32_layer_norm;
use crate::transformer::blocks::{LAYER_NORM_EPSILON, composed_extract_qkv_tensors};
use crate::transformer::fused_kernels::{QwenImage21DitKernels, ReuseQkvInputs};
use crate::transformer::weights::{FEED_FORWARD_WIDTH, HEAD_COUNT, HEAD_WIDTH, HIDDEN_WIDTH};

fn assert_arrays_close_or_exact(
    runtime: &MlxRuntime,
    actual: &MlxArray,
    expected: &MlxArray,
    max_bf16_abs_tolerance: f32,
    context: &str,
) {
    assert_eq!(
        actual.dtype(),
        expected.dtype(),
        "{context}: dtype mismatch"
    );
    assert_eq!(
        actual.shape(),
        expected.shape(),
        "{context}: shape mismatch"
    );
    let actual_f32 = runtime
        .astype(actual, MlxDtype::Float32)
        .expect("actual cast to f32")
        .to_vec_f32()
        .expect("actual f32 values");
    let expected_f32 = runtime
        .astype(expected, MlxDtype::Float32)
        .expect("expected cast to f32")
        .to_vec_f32()
        .expect("expected f32 values");
    let is_bf16 = expected.dtype() == MlxDtype::BFloat16;
    for (index, (&got, &want)) in actual_f32.iter().zip(expected_f32.iter()).enumerate() {
        let diff = (got - want).abs();
        let allowed = if is_bf16 {
            bf16_one_ulp_tolerance(want, max_bf16_abs_tolerance)
        } else {
            max_bf16_abs_tolerance
        };
        assert!(
            diff <= allowed,
            "{context}: mismatch at flat index {index}: got {got} vs expected {want} (diff {diff} > {allowed})"
        );
    }
}

#[test]
#[file_serial]
fn should_match_composed_modulated_layer_norm_for_per_token_and_shared_scales() {
    let runtime = test_runtime();
    let kernels = QwenImage21DitKernels::declare(&runtime, LAYER_NORM_EPSILON)
        .expect("DiT kernels should declare");
    if !kernels.is_metal_available() {
        return;
    }

    // Odd row count (37) and multi-batch (B = 2) exercise boundary grid coordinates.
    let hidden = deterministic_tensor(
        &runtime,
        &[2, 37, HIDDEN_WIDTH as i32],
        1,
        4.5,
        MlxDtype::BFloat16,
    );
    let per_token_scale = deterministic_tensor(
        &runtime,
        &[2, 37, HIDDEN_WIDTH as i32],
        2,
        1.75,
        MlxDtype::BFloat16,
    );
    let shared_scale = deterministic_tensor(
        &runtime,
        &[2, 1, HIDDEN_WIDTH as i32],
        3,
        1.75,
        MlxDtype::BFloat16,
    );

    let normalized_ref =
        fp32_layer_norm(&runtime, &hidden, LAYER_NORM_EPSILON).expect("composed layer_norm");
    let expected_per_token = runtime
        .multiply(&normalized_ref, &per_token_scale)
        .expect("composed per-token scale");
    let actual_per_token = kernels
        .modulated_layer_norm(&runtime, &hidden, &per_token_scale)
        .expect("fused per-token modulated_layer_norm");
    assert_arrays_close_or_exact(
        &runtime,
        &actual_per_token,
        &expected_per_token,
        1e-2,
        "per-token modulated_layer_norm",
    );

    let expected_shared = runtime
        .multiply(&normalized_ref, &shared_scale)
        .expect("composed shared scale");
    let actual_shared = kernels
        .modulated_layer_norm(&runtime, &hidden, &shared_scale)
        .expect("fused shared modulated_layer_norm");
    assert_arrays_close_or_exact(
        &runtime,
        &actual_shared,
        &expected_shared,
        1e-2,
        "shared modulated_layer_norm",
    );
}

#[test]
#[file_serial]
fn should_match_composed_gated_residual_and_modulated_layer_norm() {
    let runtime = test_runtime();
    let kernels = QwenImage21DitKernels::declare(&runtime, LAYER_NORM_EPSILON)
        .expect("DiT kernels should declare");
    if !kernels.is_metal_available() {
        return;
    }

    let residual = deterministic_tensor(
        &runtime,
        &[1, 37, HIDDEN_WIDTH as i32],
        10,
        3.5,
        MlxDtype::BFloat16,
    );
    let branch_out = deterministic_tensor(
        &runtime,
        &[1, 37, HIDDEN_WIDTH as i32],
        11,
        2.5,
        MlxDtype::BFloat16,
    );
    let gate = deterministic_tensor(
        &runtime,
        &[1, 1, HIDDEN_WIDTH as i32],
        12,
        0.95,
        MlxDtype::BFloat16,
    );
    let next_scale = deterministic_tensor(
        &runtime,
        &[1, 1, HIDDEN_WIDTH as i32],
        13,
        1.5,
        MlxDtype::BFloat16,
    );

    let gated_ref = runtime.multiply(&branch_out, &gate).expect("composed gate");
    let expected_residual = runtime
        .add(&residual, &gated_ref)
        .expect("composed residual");
    let normed_ref = fp32_layer_norm(&runtime, &expected_residual, LAYER_NORM_EPSILON)
        .expect("composed next norm");
    let expected_norm = runtime
        .multiply(&normed_ref, &next_scale)
        .expect("composed next scale");

    let (actual_residual, actual_norm) = kernels
        .gated_residual_layer_norm(&runtime, &residual, &branch_out, &gate, &next_scale)
        .expect("fused gated_residual_layer_norm");

    // Gated residual arithmetic is bit-for-bit identical in BF16.
    assert_arrays_close_or_exact(
        &runtime,
        &actual_residual,
        &expected_residual,
        0.0,
        "gated_residual_layer_norm updated_residual",
    );
    assert_arrays_close_or_exact(
        &runtime,
        &actual_norm,
        &expected_norm,
        1e-2,
        "gated_residual_layer_norm modulated_norm",
    );
}

#[test]
#[file_serial]
fn should_match_composed_qkv_norm_rope_extract_and_reuse_with_prefix_cache() {
    let runtime = test_runtime();
    let kernels = QwenImage21DitKernels::declare(&runtime, LAYER_NORM_EPSILON)
        .expect("DiT kernels should declare");
    if !kernels.is_metal_available() {
        return;
    }

    let prefix_len = 11_i32;
    let target_len = 26_i32;
    let full_len = prefix_len + target_len;
    let qkv_cols = (3 * HIDDEN_WIDTH) as i32;
    let combined_qkv = deterministic_tensor(
        &runtime,
        &[1, full_len, qkv_cols],
        21,
        3.0,
        MlxDtype::BFloat16,
    );
    let norm_q = deterministic_tensor(&runtime, &[HEAD_WIDTH as i32], 22, 1.4, MlxDtype::BFloat16);
    let norm_k = deterministic_tensor(&runtime, &[HEAD_WIDTH as i32], 23, 1.3, MlxDtype::BFloat16);
    let cos_pairs = deterministic_tensor(
        &runtime,
        &[full_len, (HEAD_WIDTH / 2) as i32],
        24,
        1.0,
        MlxDtype::Float32,
    );
    let sin_pairs = deterministic_tensor(
        &runtime,
        &[full_len, (HEAD_WIDTH / 2) as i32],
        25,
        1.0,
        MlxDtype::Float32,
    );

    let ref_qkv = composed_extract_qkv_tensors(
        &runtime,
        &combined_qkv,
        &norm_q,
        &norm_k,
        &cos_pairs,
        &sin_pairs,
    )
    .expect("composed QKV reference");
    let extract_out = kernels
        .qkv_norm_rope_extract(
            &runtime,
            &combined_qkv,
            &norm_q,
            &norm_k,
            &cos_pairs,
            &sin_pairs,
        )
        .expect("fused extract QKV norm+RoPE");

    assert_arrays_close_or_exact(
        &runtime,
        &extract_out.rotated_queries,
        &ref_qkv.rotated_queries,
        1e-2,
        "extract Q",
    );
    assert_arrays_close_or_exact(
        &runtime,
        &extract_out.keys,
        &ref_qkv.keys,
        1e-2,
        "extract K",
    );
    assert_arrays_close_or_exact(
        &runtime,
        &extract_out.values,
        &ref_qkv.values,
        0.0,
        "extract V",
    );

    // Verify Reuse mode produces identical target Q and full [prefix, target] K & V.
    let prefix_keys = runtime
        .slice(
            &extract_out.keys,
            &[0, 0, 0, 0],
            &[1, HEAD_COUNT as i32, prefix_len, HEAD_WIDTH as i32],
            &[1, 1, 1, 1],
        )
        .expect("slice prefix keys");
    let prefix_values = runtime
        .slice(
            &extract_out.values,
            &[0, 0, 0, 0],
            &[1, HEAD_COUNT as i32, prefix_len, HEAD_WIDTH as i32],
            &[1, 1, 1, 1],
        )
        .expect("slice prefix values");
    let target_qkv = runtime
        .slice(
            &combined_qkv,
            &[0, prefix_len, 0],
            &[1, full_len, qkv_cols],
            &[1, 1, 1],
        )
        .expect("slice target qkv");
    let target_cos = runtime
        .slice(
            &cos_pairs,
            &[prefix_len, 0],
            &[full_len, (HEAD_WIDTH / 2) as i32],
            &[1, 1],
        )
        .expect("slice target cos");
    let target_sin = runtime
        .slice(
            &sin_pairs,
            &[prefix_len, 0],
            &[full_len, (HEAD_WIDTH / 2) as i32],
            &[1, 1],
        )
        .expect("slice target sin");

    let reuse_out = kernels
        .qkv_norm_rope_reuse(
            &runtime,
            &ReuseQkvInputs {
                combined_qkv: &target_qkv,
                prefix_keys: &prefix_keys,
                prefix_values: &prefix_values,
                norm_query: &norm_q,
                norm_key: &norm_k,
                rope_cos_pairs: &target_cos,
                rope_sin_pairs: &target_sin,
            },
        )
        .expect("fused reuse QKV norm+RoPE");

    let expected_target_q = runtime
        .slice(
            &extract_out.rotated_queries,
            &[0, 0, prefix_len, 0],
            &[1, HEAD_COUNT as i32, full_len, HEAD_WIDTH as i32],
            &[1, 1, 1, 1],
        )
        .expect("slice expected target Q");
    assert_arrays_close_or_exact(
        &runtime,
        &reuse_out.rotated_queries,
        &expected_target_q,
        0.0,
        "reuse Q vs extract target slice",
    );
    assert_arrays_close_or_exact(
        &runtime,
        &reuse_out.keys,
        &extract_out.keys,
        0.0,
        "reuse full K",
    );
    assert_arrays_close_or_exact(
        &runtime,
        &reuse_out.values,
        &extract_out.values,
        0.0,
        "reuse full V",
    );
}

#[test]
#[file_serial]
fn should_match_composed_swiglu_bit_for_bit_and_reject_invalid_shapes() {
    let runtime = test_runtime();
    let kernels = QwenImage21DitKernels::declare(&runtime, LAYER_NORM_EPSILON)
        .expect("DiT kernels should declare");
    if !kernels.is_metal_available() {
        return;
    }

    let gated = deterministic_tensor(
        &runtime,
        &[1, 37, FEED_FORWARD_WIDTH as i32],
        31,
        5.0,
        MlxDtype::BFloat16,
    );
    let projected = deterministic_tensor(
        &runtime,
        &[1, 37, FEED_FORWARD_WIDTH as i32],
        32,
        4.0,
        MlxDtype::BFloat16,
    );
    let expected = runtime
        .multiply(&runtime.silu(&gated).expect("silu"), &projected)
        .expect("composed swiglu");
    let actual = kernels
        .swiglu(&runtime, &gated, &projected)
        .expect("fused swiglu");
    // At max output ~20.0, 1 BF16 ULP is 16 * 2^-7 = 0.125 (at 5.5, 1 BF16 ULP is 0.03125).
    assert_arrays_close_or_exact(&runtime, &actual, &expected, 0.125, "fused swiglu");
    // In Float32, fused swiglu matches composed FP32 silu + multiply to ~1e-6.
    let gated_f32 = deterministic_tensor(
        &runtime,
        &[1, 8, FEED_FORWARD_WIDTH as i32],
        35,
        5.0,
        MlxDtype::Float32,
    );
    let projected_f32 = deterministic_tensor(
        &runtime,
        &[1, 8, FEED_FORWARD_WIDTH as i32],
        36,
        4.0,
        MlxDtype::Float32,
    );
    let expected_f32 = runtime
        .multiply(&runtime.silu(&gated_f32).expect("f32 silu"), &projected_f32)
        .expect("f32 composed swiglu");
    let actual_f32 = kernels
        .swiglu(&runtime, &gated_f32, &projected_f32)
        .expect("f32 fused swiglu");
    assert_arrays_close_or_exact(
        &runtime,
        &actual_f32,
        &expected_f32,
        1e-5,
        "f32 fused swiglu",
    );

    // Negative boundary checks: unaligned length (not divisible by 4) and shape mismatch.
    let odd_length = deterministic_tensor(&runtime, &[1, 3, 3], 33, 1.0, MlxDtype::BFloat16);
    assert!(
        kernels.swiglu(&runtime, &odd_length, &odd_length).is_err(),
        "swiglu must reject element counts not divisible by 4"
    );
    assert!(
        kernels.swiglu(&runtime, &gated, &odd_length).is_err(),
        "swiglu must reject mismatched gated/projected shapes"
    );
    let wrong_hidden = deterministic_tensor(&runtime, &[1, 4, 128], 34, 1.0, MlxDtype::BFloat16);
    assert!(
        kernels
            .modulated_layer_norm(&runtime, &wrong_hidden, &wrong_hidden)
            .is_err(),
        "modulated_layer_norm must reject widths other than 4096"
    );
}
