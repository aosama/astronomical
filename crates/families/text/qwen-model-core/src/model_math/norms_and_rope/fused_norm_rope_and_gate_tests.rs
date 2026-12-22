use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::FusedNormRopeAndGateKernels;

fn test_runtime() -> MlxRuntime {
    let memory_limits = MlxMemoryLimits::new(1 << 30, 1 << 28).expect("limits");
    MlxRuntime::initialize(memory_limits).expect("MLX runtime initializes")
}

fn max_abs_diff(runtime: &MlxRuntime, actual: &MlxArray, expected: &MlxArray) -> (f32, f32) {
    let actual_f32 = runtime
        .array_to_vec_f32(&runtime.astype(actual, MlxDtype::Float32).expect("cast"))
        .expect("actual vec");
    let expected_f32 = runtime
        .array_to_vec_f32(&runtime.astype(expected, MlxDtype::Float32).expect("cast"))
        .expect("expected vec");
    assert_eq!(actual_f32.len(), expected_f32.len());
    let mut worst_abs = 0.0_f32;
    let mut worst_rel = 0.0_f32;
    for (actual_val, expected_val) in actual_f32.iter().zip(expected_f32.iter()) {
        let diff = (actual_val - expected_val).abs();
        worst_abs = worst_abs.max(diff);
        worst_rel = worst_rel.max(diff / expected_val.abs().max(1.0));
    }
    (worst_abs, worst_rel)
}

#[allow(clippy::too_many_arguments)]
fn composed_qk_norm_rope(
    runtime: &MlxRuntime,
    queries: &MlxArray,
    keys: &MlxArray,
    query_norm_weight: &MlxArray,
    key_norm_weight: &MlxArray,
    token_position_offsets: Option<&MlxArray>,
    rotary_dimension: i32,
    rope_offset_tokens: i32,
    rope_base: f32,
    rms_norm_epsilon: f32,
) -> (MlxArray, MlxArray) {
    let norm_queries = runtime
        .rms_norm(queries, query_norm_weight, rms_norm_epsilon)
        .expect("q norm");
    let norm_keys = runtime
        .rms_norm(keys, key_norm_weight, rms_norm_epsilon)
        .expect("k norm");
    let transposed_queries = runtime
        .transpose_axes(&norm_queries, &[0, 2, 1, 3])
        .expect("q transpose");
    let transposed_keys = runtime
        .transpose_axes(&norm_keys, &[0, 2, 1, 3])
        .expect("k transpose");
    match token_position_offsets {
        Some(offsets) => (
            runtime
                .rope_with_token_position_offsets(
                    &transposed_queries,
                    offsets,
                    rotary_dimension,
                    rope_base,
                )
                .expect("q tree rope"),
            runtime
                .rope_with_token_position_offsets(
                    &transposed_keys,
                    offsets,
                    rotary_dimension,
                    rope_base,
                )
                .expect("k tree rope"),
        ),
        None => (
            runtime
                .rope(
                    &transposed_queries,
                    rotary_dimension,
                    rope_base,
                    rope_offset_tokens,
                )
                .expect("q rope"),
            runtime
                .rope(
                    &transposed_keys,
                    rotary_dimension,
                    rope_base,
                    rope_offset_tokens,
                )
                .expect("k rope"),
        ),
    }
}

fn random_qk_inputs(
    runtime: &MlxRuntime,
    seed: u64,
    token_count: i32,
    query_heads: i32,
    kv_heads: i32,
    head_dim: i32,
    io_dtype: MlxDtype,
) -> (MlxArray, MlxArray, MlxArray, MlxArray) {
    let query_key = runtime.random_key(seed).expect("q key");
    let key_key = runtime.random_key(seed + 1).expect("k key");
    let q_norm_key = runtime.random_key(seed + 2).expect("qn key");
    let k_norm_key = runtime.random_key(seed + 3).expect("kn key");
    let queries = runtime
        .random_normal(
            &[1, token_count, query_heads, head_dim],
            io_dtype,
            0.0,
            1.0,
            &query_key,
        )
        .expect("queries");
    let keys = runtime
        .random_normal(
            &[1, token_count, kv_heads, head_dim],
            io_dtype,
            0.0,
            1.0,
            &key_key,
        )
        .expect("keys");
    let query_norm_weight = runtime
        .random_normal(&[head_dim], io_dtype, 1.0, 0.2, &q_norm_key)
        .expect("query_norm_weight");
    let key_norm_weight = runtime
        .random_normal(&[head_dim], io_dtype, 1.0, 0.2, &k_norm_key)
        .expect("key_norm_weight");
    (queries, keys, query_norm_weight, key_norm_weight)
}

#[allow(clippy::too_many_arguments)]
fn assert_fused_qk_matches_composed(
    runtime: &MlxRuntime,
    kernels: &FusedNormRopeAndGateKernels,
    queries: &MlxArray,
    keys: &MlxArray,
    query_norm_weight: &MlxArray,
    key_norm_weight: &MlxArray,
    token_position_offsets: Option<&MlxArray>,
    rotary_dimension: i32,
    rope_offset: i32,
    rope_base: f32,
    rms_norm_epsilon: f32,
    tolerance: f32,
    label: &str,
) -> (MlxArray, MlxArray) {
    let (expected_queries, expected_keys) = composed_qk_norm_rope(
        runtime,
        queries,
        keys,
        query_norm_weight,
        key_norm_weight,
        token_position_offsets,
        rotary_dimension,
        rope_offset,
        rope_base,
        rms_norm_epsilon,
    );
    let (actual_queries, actual_keys) = kernels
        .try_qk_norm_rope(
            runtime,
            queries,
            keys,
            query_norm_weight,
            key_norm_weight,
            token_position_offsets,
            rotary_dimension,
            rope_offset,
            false,
        )
        .expect("fused qk")
        .expect("eligible");
    let (q_abs, q_rel) = max_abs_diff(runtime, &actual_queries, &expected_queries);
    let (k_abs, k_rel) = max_abs_diff(runtime, &actual_keys, &expected_keys);
    assert!(
        q_rel < tolerance && k_rel < tolerance,
        "{label}: q=({q_abs}, rel={q_rel}) k=({k_abs}, rel={k_rel})"
    );
    (actual_queries, actual_keys)
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_composed_qk_norm_transpose_and_rope_across_dtypes_and_long_contexts() {
    let runtime = test_runtime();
    let rope_base = 10_000_000.0_f32;
    let rms_norm_epsilon = 1e-6_f32;
    let kernels = FusedNormRopeAndGateKernels::declare(&runtime, rms_norm_epsilon, rope_base)
        .expect("declare kernels");

    // BF16 has 7 mantissa bits (1 ULP = 2^-7 = 0.0078125); fusing RMSNorm into
    // RoPE in float32 avoids the intermediate BF16 round of the composed path,
    // which can differ by up to ~3 BF16 ULPs (~2.5%) at long contexts (pos 65536).
    for (io_dtype, head_dim, rotary_dimension, rope_offset, tolerance) in [
        (MlxDtype::BFloat16, 256, 64, 1_234, 2.5e-2_f32),
        (MlxDtype::BFloat16, 128, 128, 65_536, 2.5e-2_f32),
        (MlxDtype::Float16, 128, 64, 65_536, 5e-3_f32),
        (MlxDtype::Float32, 128, 128, 65_536, 5e-4_f32),
    ] {
        let (queries, keys, query_norm_weight, key_norm_weight) =
            random_qk_inputs(&runtime, 3_177, 16, 8, 2, head_dim, io_dtype);
        let label = format!("{io_dtype:?} D={head_dim} rot={rotary_dimension} pos={rope_offset}");
        assert_fused_qk_matches_composed(
            &runtime,
            &kernels,
            &queries,
            &keys,
            &query_norm_weight,
            &key_norm_weight,
            None,
            rotary_dimension,
            rope_offset,
            rope_base,
            rms_norm_epsilon,
            tolerance,
            &label,
        );
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_composed_qk_norm_rope_for_tree_positions_and_preserve_row_invariance() {
    let runtime = test_runtime();
    let rope_base = 10_000_000.0_f32;
    let rms_norm_epsilon = 1e-6_f32;
    let kernels = FusedNormRopeAndGateKernels::declare(&runtime, rms_norm_epsilon, rope_base)
        .expect("declare kernels");
    let (queries, keys, query_norm_weight, key_norm_weight) =
        random_qk_inputs(&runtime, 3_178, 16, 8, 2, 256, MlxDtype::BFloat16);
    let tree_offsets = runtime
        .array_from_i32(
            &[
                50, 51, 51, 52, 52, 53, 53, 54, 54, 55, 55, 56, 56, 57, 57, 58,
            ],
            &[16],
        )
        .expect("tree offsets");

    let (actual_queries, actual_keys) = assert_fused_qk_matches_composed(
        &runtime,
        &kernels,
        &queries,
        &keys,
        &query_norm_weight,
        &key_norm_weight,
        Some(&tree_offsets),
        64,
        0,
        rope_base,
        rms_norm_epsilon,
        2e-2,
        "tree",
    );

    // Row-exact invariance: token 7 computed inside T=16 must match T=1 bit-for-bit.
    let single_query = runtime
        .slice(&queries, &[0, 7, 0, 0], &[1, 8, 8, 256], &[1, 1, 1, 1])
        .expect("slice q");
    let single_key = runtime
        .slice(&keys, &[0, 7, 0, 0], &[1, 8, 2, 256], &[1, 1, 1, 1])
        .expect("slice k");
    let (single_out_q, single_out_k) = kernels
        .try_qk_norm_rope(
            &runtime,
            &single_query,
            &single_key,
            &query_norm_weight,
            &key_norm_weight,
            None,
            64,
            54,
            false,
        )
        .expect("single qk")
        .expect("eligible");
    let batch_row_q = runtime
        .slice(
            &actual_queries,
            &[0, 0, 7, 0],
            &[1, 8, 8, 256],
            &[1, 1, 1, 1],
        )
        .expect("slice batch q");
    let batch_row_k = runtime
        .slice(&actual_keys, &[0, 0, 7, 0], &[1, 2, 8, 256], &[1, 1, 1, 1])
        .expect("slice batch k");
    assert_eq!(max_abs_diff(&runtime, &single_out_q, &batch_row_q).0, 0.0);
    assert_eq!(max_abs_diff(&runtime, &single_out_k, &batch_row_k).0, 0.0);
}

#[test]
#[file_serial]
fn should_respect_qk_norm_rope_dtype_promotion_and_reject_ineligible_inputs() {
    let runtime = test_runtime();
    assert!(FusedNormRopeAndGateKernels::declare(&runtime, 1e-6, 0.0).is_err());
    assert!(FusedNormRopeAndGateKernels::declare(&runtime, 1e-6, f32::NAN).is_err());
    let kernels =
        FusedNormRopeAndGateKernels::declare(&runtime, 1e-6, 10_000_000.0).expect("declare");
    let (queries, keys, query_norm_weight, key_norm_weight) =
        random_qk_inputs(&runtime, 3_179, 4, 8, 2, 128, MlxDtype::BFloat16);

    // Negative: 3D M-RoPE offsets must fall back to composed ops.
    let multimodal_offsets = runtime.zeros(&[3, 1, 4], MlxDtype::Int32).expect("mrope");
    assert!(
        kernels
            .try_qk_norm_rope(
                &runtime,
                &queries,
                &keys,
                &query_norm_weight,
                &key_norm_weight,
                Some(&multimodal_offsets),
                64,
                0,
                false,
            )
            .expect("call")
            .is_none()
    );

    // Mixed (BFloat16, Float32) norm weights: Qwen3.5 (cast_back = false) must
    // fall back to preserve FP32 KV promotion (the `cast_back = true` Metal
    // path is verified separately below).
    let fp32_query_norm = runtime
        .astype(&query_norm_weight, MlxDtype::Float32)
        .expect("cast q norm");
    let fp32_key_norm = runtime
        .astype(&key_norm_weight, MlxDtype::Float32)
        .expect("cast k norm");
    assert!(
        kernels
            .try_qk_norm_rope(
                &runtime,
                &queries,
                &keys,
                &fp32_query_norm,
                &fp32_key_norm,
                None,
                64,
                0,
                false,
            )
            .expect("qwen35 fallback")
            .is_none()
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_cast_back_mixed_qk_norm_rope_to_input_dtype_when_requested() {
    let runtime = test_runtime();
    let kernels =
        FusedNormRopeAndGateKernels::declare(&runtime, 1e-6, 10_000_000.0).expect("declare");
    let (queries, keys, query_norm_weight, key_norm_weight) =
        random_qk_inputs(&runtime, 3_179, 4, 8, 2, 128, MlxDtype::BFloat16);
    let fp32_query_norm = runtime
        .astype(&query_norm_weight, MlxDtype::Float32)
        .expect("cast q norm");
    let fp32_key_norm = runtime
        .astype(&key_norm_weight, MlxDtype::Float32)
        .expect("cast k norm");
    let (qwen4_queries, qwen4_keys) = kernels
        .try_qk_norm_rope(
            &runtime,
            &queries,
            &keys,
            &fp32_query_norm,
            &fp32_key_norm,
            None,
            64,
            0,
            true,
        )
        .expect("qwen4 fused")
        .expect("qwen4 engages with cast_back");
    assert_eq!(qwen4_queries.dtype(), MlxDtype::BFloat16);
    assert_eq!(qwen4_keys.dtype(), MlxDtype::BFloat16);
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_composed_gdn_rms_norm_and_swiglu_or_sigmoid_output_gate() {
    let runtime = test_runtime();
    let recurrent_key = runtime.random_key(3_178).expect("rec key");
    let gate_key = runtime.random_key(3_179).expect("gate key");
    let norm_key = runtime.random_key(3_180).expect("norm key");
    let token_count = 1;
    let value_heads = 32;
    let head_dim = 128;
    let rms_norm_epsilon = 1e-6_f32;
    let kernels = FusedNormRopeAndGateKernels::declare(&runtime, rms_norm_epsilon, 10_000_000.0)
        .expect("declare kernels");

    for (activation_dtype, max_relative_tolerance) in [
        (MlxDtype::BFloat16, 2e-2_f32),
        (MlxDtype::Float16, 5e-3_f32),
        (MlxDtype::Float32, 1e-5_f32),
    ] {
        let recurrent_output = runtime
            .random_normal(
                &[1, token_count, value_heads, head_dim],
                activation_dtype,
                0.0,
                1.0,
                &recurrent_key,
            )
            .expect("recurrent_output");
        let output_gate = runtime
            .random_normal(
                &[1, token_count, value_heads, head_dim],
                activation_dtype,
                0.0,
                1.0,
                &gate_key,
            )
            .expect("output_gate");
        let norm_weight = runtime
            .random_normal(&[head_dim], activation_dtype, 1.0, 0.2, &norm_key)
            .expect("norm_weight");

        let normalized_f32 = runtime
            .astype(
                &runtime
                    .rms_norm(&recurrent_output, &norm_weight, rms_norm_epsilon)
                    .expect("norm"),
                MlxDtype::Float32,
            )
            .expect("norm f32");
        let gate_f32 = runtime
            .astype(&output_gate, MlxDtype::Float32)
            .expect("gate f32");
        let sigmoid_gate = runtime.sigmoid(&gate_f32).expect("sigmoid");
        let silu_gate = runtime.multiply(&gate_f32, &sigmoid_gate).expect("silu");

        for (uses_sigmoid_gate, expected_gate) in [(false, &silu_gate), (true, &sigmoid_gate)] {
            let expected_flat = runtime
                .reshape(
                    &runtime
                        .astype(
                            &runtime
                                .multiply(&normalized_f32, expected_gate)
                                .expect("mul"),
                            activation_dtype,
                        )
                        .expect("cast"),
                    &[1, token_count, value_heads * head_dim],
                )
                .expect("reshape");
            let actual_flat = kernels
                .try_rms_norm_gated_output(
                    &runtime,
                    &recurrent_output,
                    &output_gate,
                    &norm_weight,
                    uses_sigmoid_gate,
                )
                .expect("fused gdn")
                .expect("eligible");
            assert_eq!(actual_flat.shape(), expected_flat.shape());
            let (abs_diff, rel_diff) = max_abs_diff(&runtime, &actual_flat, &expected_flat);
            assert!(
                rel_diff < max_relative_tolerance,
                "gdn dtype={activation_dtype:?} sigmoid={uses_sigmoid_gate}: abs={abs_diff} rel={rel_diff}"
            );
        }
    }
}

#[test]
#[file_serial]
fn should_reject_ineligible_gdn_rms_norm_gated_output_inputs() {
    let runtime = test_runtime();
    let value_heads = 32;
    let head_dim = 128;
    let kernels =
        FusedNormRopeAndGateKernels::declare(&runtime, 1e-6_f32, 10_000_000.0).expect("declare");
    let valid_recurrent = runtime
        .zeros(&[1, 1, value_heads, head_dim], MlxDtype::BFloat16)
        .expect("valid recurrent");
    let valid_weight = runtime
        .ones(&[head_dim], MlxDtype::BFloat16)
        .expect("valid norm weight");

    // Exact boundary: T = 0, T = 2 (just above T = 1), and T = 16 defer to composed path.
    for rejected_token_count in [0, 2, 16] {
        let tensor = runtime
            .zeros(
                &[1, rejected_token_count, value_heads, head_dim],
                MlxDtype::BFloat16,
            )
            .expect("token count tensor");
        assert!(
            kernels
                .try_rms_norm_gated_output(&runtime, &tensor, &tensor, &valid_weight, false)
                .expect("token count check")
                .is_none(),
            "T={rejected_token_count} must fall back"
        );
    }

    let cases = [
        (
            "batch != 1",
            runtime
                .zeros(&[2, 1, value_heads, head_dim], MlxDtype::BFloat16)
                .expect("b2"),
            runtime
                .zeros(&[2, 1, value_heads, head_dim], MlxDtype::BFloat16)
                .expect("b2 gate"),
            valid_weight.retain().expect("w"),
        ),
        (
            "mixed norm weight dtype",
            valid_recurrent.retain().expect("r"),
            valid_recurrent.retain().expect("g"),
            runtime.ones(&[head_dim], MlxDtype::Float32).expect("fp32w"),
        ),
        (
            "mixed gate dtype",
            valid_recurrent.retain().expect("r"),
            runtime
                .zeros(&[1, 1, value_heads, head_dim], MlxDtype::Float16)
                .expect("fp16g"),
            valid_weight.retain().expect("w"),
        ),
        (
            "mismatched gate shape",
            valid_recurrent.retain().expect("r"),
            runtime
                .zeros(&[1, 1, value_heads, head_dim / 2], MlxDtype::BFloat16)
                .expect("halfg"),
            valid_weight.retain().expect("w"),
        ),
        (
            "wrong norm weight shape",
            valid_recurrent.retain().expect("r"),
            valid_recurrent.retain().expect("g"),
            runtime
                .ones(&[head_dim / 2], MlxDtype::BFloat16)
                .expect("halfw"),
        ),
        (
            "unsupported integer dtype",
            runtime
                .zeros(&[1, 1, value_heads, head_dim], MlxDtype::Int32)
                .expect("i32r"),
            runtime
                .zeros(&[1, 1, value_heads, head_dim], MlxDtype::Int32)
                .expect("i32g"),
            runtime.ones(&[head_dim], MlxDtype::Int32).expect("i32w"),
        ),
    ];
    for (label, recurrent, gate, weight) in &cases {
        assert!(
            kernels
                .try_rms_norm_gated_output(&runtime, recurrent, gate, weight, false)
                .expect(label)
                .is_none(),
            "{label} must fall back"
        );
    }
}

#[test]
#[file_serial]
fn should_return_none_for_valid_inputs_when_metal_is_unavailable() {
    if mlx_bridge::metal_is_available().unwrap_or(false) {
        return;
    }
    let runtime = test_runtime();
    let kernels =
        FusedNormRopeAndGateKernels::declare(&runtime, 1e-6_f32, 10_000_000.0).expect("declare");
    let (queries, keys, q_weight, k_weight) =
        random_qk_inputs(&runtime, 3_181, 1, 4, 2, 64, MlxDtype::BFloat16);
    assert!(
        kernels
            .try_qk_norm_rope(
                &runtime, &queries, &keys, &q_weight, &k_weight, None, 64, 0, true
            )
            .expect("qk fallback without Metal")
            .is_none()
    );
    let recurrent = runtime
        .zeros(&[1, 1, 4, 64], MlxDtype::BFloat16)
        .expect("r");
    let gate = runtime
        .zeros(&[1, 1, 4, 64], MlxDtype::BFloat16)
        .expect("g");
    let weight = runtime.ones(&[64], MlxDtype::BFloat16).expect("w");
    assert!(
        kernels
            .try_rms_norm_gated_output(&runtime, &recurrent, &gate, &weight, false)
            .expect("gdn fallback without Metal")
            .is_none()
    );
    let combined_qkv = runtime
        .zeros(&[1, 1, (2 * 4 + 2 * 2) * 64], MlxDtype::BFloat16)
        .expect("combined qkv");
    assert!(
        kernels
            .try_fused_qkv_norm_rope_gate(
                &runtime,
                &combined_qkv,
                4,
                2,
                64,
                &q_weight,
                &k_weight,
                None,
                64,
                0,
                true,
            )
            .expect("fused qkv fallback without Metal")
            .is_none()
    );
    let combined_linear = runtime
        .zeros(&[1, 1, 8 * 64], MlxDtype::BFloat16)
        .expect("combined linear");
    assert!(
        kernels
            .try_rms_norm_gated_output_from_fused(
                &runtime,
                &recurrent,
                &combined_linear,
                4 * 64,
                &weight,
                true,
            )
            .expect("fused gdn gate fallback without Metal")
            .is_none()
    );
}

#[path = "fused_norm_rope_and_gate_zero_copy_tests.rs"]
mod zero_copy_tests;
