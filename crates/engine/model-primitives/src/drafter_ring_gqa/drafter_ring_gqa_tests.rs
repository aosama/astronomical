use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    DRAFTER_RING_GQA_HEAD_DIMENSION, DrafterRingGqaInputs, DrafterRingGqaKernels, drafter_ring_gqa,
    drafter_ring_gqa_accepts,
};

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 128 * 1024 * 1024).expect("limits"),
    )
    .expect("runtime")
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_masked_sdpa_across_warmup_wrap_around_and_trained_block_clip() {
    let runtime = test_runtime();
    let kernels = DrafterRingGqaKernels::declare().expect("declares");
    let key = runtime.random_key(3576).expect("key");
    let capacity = 15_i32; // sliding_window = 16
    let scale = (DRAFTER_RING_GQA_HEAD_DIMENSION as f32).powf(-0.5);

    let ring_k = runtime
        .random_normal(&[1, 2, capacity, 256], MlxDtype::BFloat16, 0.0, 0.2, &key)
        .unwrap();
    let ring_v = runtime
        .random_normal(&[1, 2, capacity, 256], MlxDtype::BFloat16, 0.0, 0.2, &key)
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

    // Test both partial warmup (filled=6, cursor=6, q=8, bidirectional) and
    // wrapped full ring with trained-boundary clip (filled=15, cursor=9, offset=3, q=16, causal/non-causal).
    for (filled, cursor, q_rows, offset, causal) in [
        (6_i32, 6_i32, 8_i32, 0_i32, false),
        (15, 9, 16, 3, false),
        (15, 9, 16, 3, true),
    ] {
        let q_slice = runtime
            .slice(
                &queries,
                &[0, 0, 0, 0],
                &[1, 16, q_rows, 256],
                &[1, 1, 1, 1],
            )
            .unwrap();
        let ring_out = drafter_ring_gqa(
            &runtime,
            &kernels,
            &DrafterRingGqaInputs {
                block_queries: &q_slice,
                ring_keys: &ring_k,
                ring_values: &ring_v,
                block_keys: &combined_bk,
                block_values: &combined_bv,
                filled_count: filled,
                write_cursor: cursor,
                block_row_offset: offset,
                block_is_causal: causal,
                trained_block_row_count: 8,
                logit_scale: scale,
            },
        )
        .unwrap();

        let ordered_ctx_k = if filled < capacity {
            runtime
                .slice(&ring_k, &[0, 0, 0, 0], &[1, 2, filled, 256], &[1, 1, 1, 1])
                .unwrap()
        } else {
            let tail = runtime
                .slice(
                    &ring_k,
                    &[0, 0, cursor, 0],
                    &[1, 2, capacity, 256],
                    &[1, 1, 1, 1],
                )
                .unwrap();
            let head = runtime
                .slice(&ring_k, &[0, 0, 0, 0], &[1, 2, cursor, 256], &[1, 1, 1, 1])
                .unwrap();
            runtime.concatenate_axis(&[&tail, &head], 2).unwrap()
        };
        let ordered_ctx_v = if filled < capacity {
            runtime
                .slice(&ring_v, &[0, 0, 0, 0], &[1, 2, filled, 256], &[1, 1, 1, 1])
                .unwrap()
        } else {
            let tail = runtime
                .slice(
                    &ring_v,
                    &[0, 0, cursor, 0],
                    &[1, 2, capacity, 256],
                    &[1, 1, 1, 1],
                )
                .unwrap();
            let head = runtime
                .slice(&ring_v, &[0, 0, 0, 0], &[1, 2, cursor, 256], &[1, 1, 1, 1])
                .unwrap();
            runtime.concatenate_axis(&[&tail, &head], 2).unwrap()
        };
        let blk_k = runtime
            .slice(
                &combined_bk,
                &[0, 0, offset, 0],
                &[1, 2, offset + q_rows, 256],
                &[1, 1, 1, 1],
            )
            .unwrap();
        let blk_v = runtime
            .slice(
                &combined_bv,
                &[0, 0, offset, 0],
                &[1, 2, offset + q_rows, 256],
                &[1, 1, 1, 1],
            )
            .unwrap();
        let full_k = runtime
            .concatenate_axis(&[&ordered_ctx_k, &blk_k], 2)
            .unwrap();
        let full_v = runtime
            .concatenate_axis(&[&ordered_ctx_v, &blk_v], 2)
            .unwrap();

        let total_kv = filled + q_rows;
        let mut mask_vals = vec![0.0_f32; (q_rows * total_kv) as usize];
        for qr in 0..q_rows {
            for kc in 0..total_kv {
                let visible = if kc < filled {
                    (filled + qr) < kc + (capacity + 1)
                } else {
                    let bc = kc - filled;
                    let trained_ok = !(qr < 8 && bc >= 8);
                    let causal_ok = !causal || bc <= qr;
                    trained_ok && causal_ok
                };
                if !visible {
                    mask_vals[(qr * total_kv + kc) as usize] = f32::NEG_INFINITY;
                }
            }
        }
        let mask = runtime
            .astype(
                &runtime
                    .array_from_f32(&mask_vals, &[1, 1, q_rows, total_kv])
                    .unwrap(),
                MlxDtype::BFloat16,
            )
            .unwrap();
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
            .zip(expected_f32.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 5e-3,
            "ring GQA diverged by {max_diff} (filled={filled}, cursor={cursor}, q={q_rows}, causal={causal})"
        );
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_reject_unsupported_dtypes_gqa_ratios_and_cursor_bounds() {
    let runtime = test_runtime();
    let fp32_q = runtime.zeros(&[1, 16, 8, 256], MlxDtype::Float32).unwrap();
    let fp32_rk = runtime.zeros(&[1, 2, 16, 256], MlxDtype::Float32).unwrap();
    let fp32_bk = runtime.zeros(&[1, 2, 8, 256], MlxDtype::Float32).unwrap();
    assert!(!drafter_ring_gqa_accepts(&DrafterRingGqaInputs {
        block_queries: &fp32_q,
        ring_keys: &fp32_rk,
        ring_values: &fp32_rk,
        block_keys: &fp32_bk,
        block_values: &fp32_bk,
        filled_count: 0,
        write_cursor: 0,
        block_row_offset: 0,
        block_is_causal: false,
        trained_block_row_count: 8,
        logit_scale: 0.0625,
    }));

    let bf16_q_bad_ratio = runtime.zeros(&[1, 8, 8, 256], MlxDtype::BFloat16).unwrap();
    let bf16_rk = runtime.zeros(&[1, 2, 16, 256], MlxDtype::BFloat16).unwrap();
    let bf16_bk = runtime.zeros(&[1, 2, 8, 256], MlxDtype::BFloat16).unwrap();
    assert!(!drafter_ring_gqa_accepts(&DrafterRingGqaInputs {
        block_queries: &bf16_q_bad_ratio,
        ring_keys: &bf16_rk,
        ring_values: &bf16_rk,
        block_keys: &bf16_bk,
        block_values: &bf16_bk,
        filled_count: 0,
        write_cursor: 0,
        block_row_offset: 0,
        block_is_causal: false,
        trained_block_row_count: 8,
        logit_scale: 0.0625,
    }));

    let bf16_q = runtime.zeros(&[1, 16, 8, 256], MlxDtype::BFloat16).unwrap();
    assert!(!drafter_ring_gqa_accepts(&DrafterRingGqaInputs {
        block_queries: &bf16_q,
        ring_keys: &bf16_rk,
        ring_values: &bf16_rk,
        block_keys: &bf16_bk,
        block_values: &bf16_bk,
        filled_count: 5,
        write_cursor: 16, // out of [0, capacity)
        block_row_offset: 0,
        block_is_causal: false,
        trained_block_row_count: 8,
        logit_scale: 0.0625,
    }));

    let kernels = DrafterRingGqaKernels::declare().expect("declares");
    assert!(
        drafter_ring_gqa(
            &runtime,
            &kernels,
            &DrafterRingGqaInputs {
                block_queries: &fp32_q,
                ring_keys: &fp32_rk,
                ring_values: &fp32_rk,
                block_keys: &fp32_bk,
                block_values: &fp32_bk,
                filled_count: 0,
                write_cursor: 0,
                block_row_offset: 0,
                block_is_causal: false,
                trained_block_row_count: 8,
                logit_scale: 0.0625,
            },
        )
        .is_err()
    );
    let fallback_snap = kernels.telemetry_snapshot();
    assert_eq!(fallback_snap.attempted_calls, 1);
    assert_eq!(fallback_snap.served_calls, 0);
    assert_eq!(fallback_snap.shape_or_dtype_fallbacks, 1);
}
