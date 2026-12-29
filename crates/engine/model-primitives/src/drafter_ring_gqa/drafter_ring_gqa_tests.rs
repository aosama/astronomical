use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    DRAFTER_RING_GQA_HEAD_DIMENSION, DrafterRingGqaInputs, DrafterRingGqaKernels,
    DrafterRingGqaTelemetrySnapshot, declare_and_prove_drafter_ring_gqa_kernels, drafter_ring_gqa,
    drafter_ring_gqa_accepts, prove_drafter_ring_gqa_kernels,
};

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 128 * 1024 * 1024).expect("limits"),
    )
    .expect("runtime")
}

fn zero_offset_ring_inputs<'a>(
    queries: &'a mlx_bridge::MlxArray,
    ring_kv: &'a mlx_bridge::MlxArray,
    block_kv: &'a mlx_bridge::MlxArray,
    (filled_count, write_cursor): (i32, i32),
) -> DrafterRingGqaInputs<'a> {
    DrafterRingGqaInputs {
        block_queries: queries,
        ring_keys: ring_kv,
        ring_values: ring_kv,
        block_keys: block_kv,
        block_values: block_kv,
        filled_count,
        write_cursor,
        block_row_offset: 0,
        block_is_causal: false,
        trained_block_row_count: 8,
        logit_scale: 0.0625,
    }
}

fn ordered_ring_context(
    runtime: &MlxRuntime,
    ring_slab: &mlx_bridge::MlxArray,
    filled: i32,
    cursor: i32,
    capacity: i32,
) -> mlx_bridge::MlxArray {
    if filled < capacity {
        return runtime
            .slice(
                ring_slab,
                &[0, 0, 0, 0],
                &[1, 2, filled, 256],
                &[1, 1, 1, 1],
            )
            .unwrap();
    }
    let tail = runtime
        .slice(
            ring_slab,
            &[0, 0, cursor, 0],
            &[1, 2, capacity, 256],
            &[1, 1, 1, 1],
        )
        .unwrap();
    let head = runtime
        .slice(
            ring_slab,
            &[0, 0, 0, 0],
            &[1, 2, cursor, 256],
            &[1, 1, 1, 1],
        )
        .unwrap();
    runtime.concatenate_axis(&[&tail, &head], 2).unwrap()
}

fn build_drafter_ring_reference_mask(
    runtime: &MlxRuntime,
    filled: i32,
    q_rows: i32,
    capacity: i32,
    causal: bool,
) -> mlx_bridge::MlxArray {
    let total_kv = filled + q_rows;
    let mut mask_vals = vec![0.0_f32; (q_rows * total_kv) as usize];
    for qr in 0..q_rows {
        for kc in 0..total_kv {
            let visible = if kc < filled {
                (filled + qr) < kc + (capacity + 1)
            } else {
                let bc = kc - filled;
                !(qr < 8 && bc >= 8) && (!causal || bc <= qr)
            };
            if !visible {
                mask_vals[(qr * total_kv + kc) as usize] = f32::NEG_INFINITY;
            }
        }
    }
    runtime
        .astype(
            &runtime
                .array_from_f32(&mask_vals, &[1, 1, q_rows, total_kv])
                .unwrap(),
            MlxDtype::BFloat16,
        )
        .unwrap()
}

#[allow(clippy::too_many_arguments)]
fn assert_single_ring_case_matches_masked_sdpa(
    runtime: &MlxRuntime,
    kernels: &DrafterRingGqaKernels,
    queries: &mlx_bridge::MlxArray,
    ring_k: &mlx_bridge::MlxArray,
    ring_v: &mlx_bridge::MlxArray,
    combined_bk: &mlx_bridge::MlxArray,
    combined_bv: &mlx_bridge::MlxArray,
    (filled, cursor, q_rows, offset, causal): (i32, i32, i32, i32, bool),
) {
    let capacity = 15_i32;
    let scale = (DRAFTER_RING_GQA_HEAD_DIMENSION as f32).powf(-0.5);
    let q_slice = runtime
        .slice(queries, &[0, 0, 0, 0], &[1, 16, q_rows, 256], &[1, 1, 1, 1])
        .unwrap();
    let ring_out = drafter_ring_gqa(
        runtime,
        kernels,
        &DrafterRingGqaInputs {
            block_queries: &q_slice,
            ring_keys: ring_k,
            ring_values: ring_v,
            block_keys: combined_bk,
            block_values: combined_bv,
            filled_count: filled,
            write_cursor: cursor,
            block_row_offset: offset,
            block_is_causal: causal,
            trained_block_row_count: 8,
            logit_scale: scale,
        },
    )
    .unwrap();
    let blk_k = runtime
        .slice(
            combined_bk,
            &[0, 0, offset, 0],
            &[1, 2, offset + q_rows, 256],
            &[1, 1, 1, 1],
        )
        .unwrap();
    let blk_v = runtime
        .slice(
            combined_bv,
            &[0, 0, offset, 0],
            &[1, 2, offset + q_rows, 256],
            &[1, 1, 1, 1],
        )
        .unwrap();
    let full_k = runtime
        .concatenate_axis(
            &[
                &ordered_ring_context(runtime, ring_k, filled, cursor, capacity),
                &blk_k,
            ],
            2,
        )
        .unwrap();
    let full_v = runtime
        .concatenate_axis(
            &[
                &ordered_ring_context(runtime, ring_v, filled, cursor, capacity),
                &blk_v,
            ],
            2,
        )
        .unwrap();
    let mask = build_drafter_ring_reference_mask(runtime, filled, q_rows, capacity, causal);
    let expected = runtime
        .masked_scaled_dot_product_attention(&q_slice, &full_k, &full_v, scale, &mask)
        .unwrap();
    let actual_f32 = runtime
        .astype(&ring_out, MlxDtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let expected_f32 = runtime
        .astype(&expected, MlxDtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let max_diff = actual_f32
        .iter()
        .zip(&expected_f32)
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 5e-3, "ring GQA diverged by {max_diff}");
}

fn assert_ring_warmup_and_wrap_parity(runtime: &MlxRuntime, kernels: &DrafterRingGqaKernels) {
    let key = runtime.random_key(3576).expect("key");
    let ring_k = runtime
        .random_normal(&[1, 2, 15, 256], MlxDtype::BFloat16, 0.0, 0.2, &key)
        .unwrap();
    let ring_v = runtime
        .random_normal(&[1, 2, 15, 256], MlxDtype::BFloat16, 0.0, 0.2, &key)
        .unwrap();
    let queries = runtime
        .random_normal(&[1, 16, 16, 256], MlxDtype::BFloat16, 0.0, 0.2, &key)
        .unwrap();
    let combined_bk = runtime
        .random_normal(&[1, 2, 19, 256], MlxDtype::BFloat16, 0.0, 0.2, &key)
        .unwrap();
    let combined_bv = runtime
        .random_normal(&[1, 2, 19, 256], MlxDtype::BFloat16, 0.0, 0.2, &key)
        .unwrap();

    for case in [
        (6, 6, 8, 0, false),
        (15, 9, 16, 3, false),
        (15, 9, 16, 3, true),
    ] {
        assert_single_ring_case_matches_masked_sdpa(
            runtime,
            kernels,
            &queries,
            &ring_k,
            &ring_v,
            &combined_bk,
            &combined_bv,
            case,
        );
    }
}

fn assert_orthogonal_probes_and_refusals(runtime: &MlxRuntime, kernels: &DrafterRingGqaKernels) {
    // Orthogonal sample covering every supported head_dim (64, 128, 256), every
    // supported GQA ratio (1, 2, 4, 8, 16), and both BF16 and FP16 in 5 probes
    // instead of a redundant 30-way cartesian product.
    for (head_dim, gqa_ratio, dtype) in [
        (64_i32, 1_i32, MlxDtype::BFloat16),
        (128, 2, MlxDtype::Float16),
        (128, 4, MlxDtype::BFloat16),
        (256, 8, MlxDtype::BFloat16),
        (256, 16, MlxDtype::Float16),
    ] {
        assert!(
            prove_drafter_ring_gqa_kernels(runtime, kernels, dtype, head_dim, 2 * gqa_ratio, 2)
                .expect("probe runs")
        );
    }
    assert!(
        !prove_drafter_ring_gqa_kernels(runtime, kernels, MlxDtype::Float32, 128, 8, 2)
            .expect("probe declines fp32")
    );
    let proven = declare_and_prove_drafter_ring_gqa_kernels(runtime, 128, 16, 4, Some(64))
        .expect("declare and prove")
        .expect("supported geometry proves");
    assert_eq!(
        proven.telemetry_snapshot(),
        DrafterRingGqaTelemetrySnapshot::default()
    );

    let fp32_q = runtime.zeros(&[1, 16, 8, 256], MlxDtype::Float32).unwrap();
    let fp32_rk = runtime.zeros(&[1, 2, 16, 256], MlxDtype::Float32).unwrap();
    let fp32_bk = runtime.zeros(&[1, 2, 8, 256], MlxDtype::Float32).unwrap();
    let bf16_rk = runtime.zeros(&[1, 2, 16, 256], MlxDtype::BFloat16).unwrap();
    let bf16_bk = runtime.zeros(&[1, 2, 8, 256], MlxDtype::BFloat16).unwrap();
    let bad_ratio_q = runtime.zeros(&[1, 6, 8, 256], MlxDtype::BFloat16).unwrap();
    let valid_q = runtime.zeros(&[1, 16, 8, 256], MlxDtype::BFloat16).unwrap();
    assert!(!drafter_ring_gqa_accepts(&zero_offset_ring_inputs(
        &fp32_q,
        &fp32_rk,
        &fp32_bk,
        (0, 0)
    )));
    assert!(!drafter_ring_gqa_accepts(&zero_offset_ring_inputs(
        &bad_ratio_q,
        &bf16_rk,
        &bf16_bk,
        (0, 0)
    )));
    assert!(!drafter_ring_gqa_accepts(&zero_offset_ring_inputs(
        &valid_q,
        &bf16_rk,
        &bf16_bk,
        (5, 16)
    )));
    assert!(
        drafter_ring_gqa(
            runtime,
            kernels,
            &zero_offset_ring_inputs(&fp32_q, &fp32_rk, &fp32_bk, (0, 0)),
        )
        .is_err()
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_masked_sdpa_prove_supported_geometries_and_reject_invalid_ring_inputs() {
    let runtime = test_runtime();
    let kernels = DrafterRingGqaKernels::declare().expect("declares");
    assert_ring_warmup_and_wrap_parity(&runtime, &kernels);
    assert_orthogonal_probes_and_refusals(&runtime, &kernels);
}
