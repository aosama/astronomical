use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::FusedNormRopeAndGateKernels;

pub(crate) fn test_runtime() -> MlxRuntime {
    let memory_limits = MlxMemoryLimits::new(1 << 30, 1 << 28).expect("limits");
    MlxRuntime::initialize(memory_limits).expect("MLX runtime initializes")
}

pub(crate) fn max_abs_diff(
    runtime: &MlxRuntime,
    actual: &MlxArray,
    expected: &MlxArray,
) -> (f32, f32) {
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

fn assert_qk_norm_rope_across_dtypes(
    runtime: &MlxRuntime,
    kernels: &FusedNormRopeAndGateKernels,
    rope_base: f32,
    rms_norm_epsilon: f32,
) {
    for (io_dtype, head_dim, rotary_dimension, rope_offset, tolerance) in [
        (MlxDtype::BFloat16, 256, 64, 1_234, 2.5e-2_f32),
        (MlxDtype::BFloat16, 128, 128, 65_536, 2.5e-2_f32),
        (MlxDtype::Float16, 128, 64, 65_536, 5e-3_f32),
        (MlxDtype::Float32, 128, 128, 65_536, 5e-4_f32),
    ] {
        let (queries, keys, query_norm_weight, key_norm_weight) =
            random_qk_inputs(runtime, 3_177, 16, 8, 2, head_dim, io_dtype);
        let label = format!("{io_dtype:?} D={head_dim} rot={rotary_dimension} pos={rope_offset}");
        assert_fused_qk_matches_composed(
            runtime,
            kernels,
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

fn assert_qk_norm_rope_tree_and_cast_back(
    runtime: &MlxRuntime,
    kernels: &FusedNormRopeAndGateKernels,
    rope_base: f32,
    rms_norm_epsilon: f32,
) {
    let (tree_q, tree_k, tree_qn, tree_kn) =
        random_qk_inputs(runtime, 3_178, 16, 8, 2, 256, MlxDtype::BFloat16);
    let tree_offsets = runtime
        .array_from_i32(
            &[
                50, 51, 51, 52, 52, 53, 53, 54, 54, 55, 55, 56, 56, 57, 57, 58,
            ],
            &[16],
        )
        .unwrap();
    let (actual_q, actual_k) = assert_fused_qk_matches_composed(
        runtime,
        kernels,
        &tree_q,
        &tree_k,
        &tree_qn,
        &tree_kn,
        Some(&tree_offsets),
        64,
        0,
        rope_base,
        rms_norm_epsilon,
        2e-2,
        "tree",
    );
    let single_q = runtime
        .slice(&tree_q, &[0, 7, 0, 0], &[1, 8, 8, 256], &[1, 1, 1, 1])
        .unwrap();
    let single_k = runtime
        .slice(&tree_k, &[0, 7, 0, 0], &[1, 8, 2, 256], &[1, 1, 1, 1])
        .unwrap();
    let (single_out_q, single_out_k) = kernels
        .try_qk_norm_rope(
            runtime, &single_q, &single_k, &tree_qn, &tree_kn, None, 64, 54, false,
        )
        .unwrap()
        .unwrap();
    let batch_row_q = runtime
        .slice(&actual_q, &[0, 0, 7, 0], &[1, 8, 8, 256], &[1, 1, 1, 1])
        .unwrap();
    let batch_row_k = runtime
        .slice(&actual_k, &[0, 0, 7, 0], &[1, 2, 8, 256], &[1, 1, 1, 1])
        .unwrap();
    assert_eq!(max_abs_diff(runtime, &single_out_q, &batch_row_q).0, 0.0);
    assert_eq!(max_abs_diff(runtime, &single_out_k, &batch_row_k).0, 0.0);

    let (mixed_q, mixed_k, mixed_qn, mixed_kn) =
        random_qk_inputs(runtime, 3_179, 4, 8, 2, 128, MlxDtype::BFloat16);
    let fp32_qn = runtime.astype(&mixed_qn, MlxDtype::Float32).unwrap();
    let fp32_kn = runtime.astype(&mixed_kn, MlxDtype::Float32).unwrap();
    let (cast_q, cast_k) = kernels
        .try_qk_norm_rope(
            runtime, &mixed_q, &mixed_k, &fp32_qn, &fp32_kn, None, 64, 0, true,
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        (cast_q.dtype(), cast_k.dtype()),
        (MlxDtype::BFloat16, MlxDtype::BFloat16)
    );
}

fn assert_gdn_rms_norm_gated_output_parity(
    runtime: &MlxRuntime,
    kernels: &FusedNormRopeAndGateKernels,
    rms_norm_epsilon: f32,
) {
    let recurrent_key = runtime.random_key(3_178).unwrap();
    let gate_key = runtime.random_key(3_179).unwrap();
    let norm_key = runtime.random_key(3_180).unwrap();
    for (activation_dtype, max_relative_tolerance) in [
        (MlxDtype::BFloat16, 2e-2_f32),
        (MlxDtype::Float16, 5e-3_f32),
        (MlxDtype::Float32, 1e-5_f32),
    ] {
        let recurrent = runtime
            .random_normal(&[1, 1, 32, 128], activation_dtype, 0.0, 1.0, &recurrent_key)
            .unwrap();
        let gate = runtime
            .random_normal(&[1, 1, 32, 128], activation_dtype, 0.0, 1.0, &gate_key)
            .unwrap();
        let norm_weight = runtime
            .random_normal(&[128], activation_dtype, 1.0, 0.2, &norm_key)
            .unwrap();
        let norm_f32 = runtime
            .astype(
                &runtime
                    .rms_norm(&recurrent, &norm_weight, rms_norm_epsilon)
                    .unwrap(),
                MlxDtype::Float32,
            )
            .unwrap();
        let gate_f32 = runtime.astype(&gate, MlxDtype::Float32).unwrap();
        let sigmoid_gate = runtime.sigmoid(&gate_f32).unwrap();
        let silu_gate = runtime.multiply(&gate_f32, &sigmoid_gate).unwrap();

        for (uses_sigmoid_gate, expected_gate) in [(false, &silu_gate), (true, &sigmoid_gate)] {
            let expected_flat = runtime
                .reshape(
                    &runtime
                        .astype(
                            &runtime.multiply(&norm_f32, expected_gate).unwrap(),
                            activation_dtype,
                        )
                        .unwrap(),
                    &[1, 1, 32 * 128],
                )
                .unwrap();
            let actual_flat = kernels
                .try_rms_norm_gated_output(
                    runtime,
                    &recurrent,
                    &gate,
                    &norm_weight,
                    uses_sigmoid_gate,
                )
                .unwrap()
                .unwrap();
            assert_eq!(actual_flat.shape(), expected_flat.shape());
            assert!(max_abs_diff(runtime, &actual_flat, &expected_flat).1 < max_relative_tolerance);
        }
    }
}

fn assert_qk_ineligible_refusals(runtime: &MlxRuntime, kernels: &FusedNormRopeAndGateKernels) {
    assert!(FusedNormRopeAndGateKernels::declare(runtime, 1e-6, 0.0).is_err());
    assert!(FusedNormRopeAndGateKernels::declare(runtime, 1e-6, f32::NAN).is_err());
    let (queries, keys, qn, kn) =
        random_qk_inputs(runtime, 3_179, 4, 8, 2, 128, MlxDtype::BFloat16);
    let mrope = runtime.zeros(&[3, 1, 4], MlxDtype::Int32).unwrap();
    assert!(
        kernels
            .try_qk_norm_rope(
                runtime,
                &queries,
                &keys,
                &qn,
                &kn,
                Some(&mrope),
                64,
                0,
                false
            )
            .unwrap()
            .is_none()
    );
    let fp32_qn = runtime.astype(&qn, MlxDtype::Float32).unwrap();
    let fp32_kn = runtime.astype(&kn, MlxDtype::Float32).unwrap();
    assert!(
        kernels
            .try_qk_norm_rope(
                runtime, &queries, &keys, &fp32_qn, &fp32_kn, None, 64, 0, false
            )
            .unwrap()
            .is_none()
    );
}

fn assert_gdn_ineligible_refusals(runtime: &MlxRuntime, kernels: &FusedNormRopeAndGateKernels) {
    let valid_r = runtime.zeros(&[1, 1, 32, 128], MlxDtype::BFloat16).unwrap();
    let valid_w = runtime.ones(&[128], MlxDtype::BFloat16).unwrap();
    for rejected_tokens in [0, 2, 16] {
        let tensor = runtime
            .zeros(&[1, rejected_tokens, 32, 128], MlxDtype::BFloat16)
            .unwrap();
        assert!(
            kernels
                .try_rms_norm_gated_output(runtime, &tensor, &tensor, &valid_w, false)
                .unwrap()
                .is_none()
        );
    }
    let bad_cases = [
        (
            runtime.zeros(&[2, 1, 32, 128], MlxDtype::BFloat16).unwrap(),
            runtime.zeros(&[2, 1, 32, 128], MlxDtype::BFloat16).unwrap(),
            valid_w.retain().unwrap(),
        ),
        (
            valid_r.retain().unwrap(),
            valid_r.retain().unwrap(),
            runtime.ones(&[128], MlxDtype::Float32).unwrap(),
        ),
        (
            valid_r.retain().unwrap(),
            runtime.zeros(&[1, 1, 32, 128], MlxDtype::Float16).unwrap(),
            valid_w.retain().unwrap(),
        ),
        (
            valid_r.retain().unwrap(),
            runtime.zeros(&[1, 1, 32, 64], MlxDtype::BFloat16).unwrap(),
            valid_w.retain().unwrap(),
        ),
        (
            valid_r.retain().unwrap(),
            valid_r.retain().unwrap(),
            runtime.ones(&[64], MlxDtype::BFloat16).unwrap(),
        ),
        (
            runtime.zeros(&[1, 1, 32, 128], MlxDtype::Int32).unwrap(),
            runtime.zeros(&[1, 1, 32, 128], MlxDtype::Int32).unwrap(),
            runtime.ones(&[128], MlxDtype::Int32).unwrap(),
        ),
    ];
    for (rec, gate, weight) in &bad_cases {
        assert!(
            kernels
                .try_rms_norm_gated_output(runtime, rec, gate, weight, false)
                .unwrap()
                .is_none()
        );
    }
}

#[test]
#[file_serial]
fn should_match_composed_qk_norm_rope_and_gdn_gated_output_and_refuse_ineligible_inputs() {
    let runtime = test_runtime();
    let rope_base = 10_000_000.0_f32;
    let rms_norm_epsilon = 1e-6_f32;
    let kernels = FusedNormRopeAndGateKernels::declare(&runtime, rms_norm_epsilon, rope_base)
        .expect("declare");
    assert_qk_ineligible_refusals(&runtime, &kernels);
    assert_gdn_ineligible_refusals(&runtime, &kernels);

    if !mlx_bridge::metal_is_available().unwrap_or(false) {
        let (q, k, q_w, k_w) = random_qk_inputs(&runtime, 3_181, 1, 4, 2, 64, MlxDtype::BFloat16);
        assert!(
            kernels
                .try_qk_norm_rope(&runtime, &q, &k, &q_w, &k_w, None, 64, 0, true)
                .unwrap()
                .is_none()
        );
        return;
    }

    assert_qk_norm_rope_across_dtypes(&runtime, &kernels, rope_base, rms_norm_epsilon);
    assert_qk_norm_rope_tree_and_cast_back(&runtime, &kernels, rope_base, rms_norm_epsilon);
    assert_gdn_rms_norm_gated_output_parity(&runtime, &kernels, rms_norm_epsilon);
}

#[path = "fused_norm_rope_and_gate_zero_copy_tests.rs"]
mod zero_copy_tests;
