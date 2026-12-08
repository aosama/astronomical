//! GPU exactness and validation tests for `astro_primitive_softmax_pool_index_keys`.

use mlx_bridge::MlxDtype;
use serial_test::file_serial;

use super::test_helpers::{
    cast_deterministic_array, deterministic_values, max_abs_diff, test_runtime,
};
use super::{softmax_pool_index_keys, softmax_pool_index_keys_kernel};

fn host_softmax_pool_reference(
    raw_keys: &[f32],
    probe_query: &[f32],
    batch_size: usize,
    total_tokens: usize,
    head_dim: usize,
    compress_ratio: usize,
) -> Vec<f32> {
    let complete_blocks = total_tokens / compress_ratio;
    let inv_sqrt_d = 1.0_f32 / (head_dim as f32).sqrt();
    let mut pooled = vec![0.0_f32; batch_size * complete_blocks * head_dim];
    for batch_index in 0..batch_size {
        for block_index in 0..complete_blocks {
            let mut scores = vec![0.0_f32; compress_ratio];
            let mut max_score = f32::NEG_INFINITY;
            for (sub_token, score_slot) in scores.iter_mut().enumerate() {
                let token_index = block_index * compress_ratio + sub_token;
                let row_offset = (batch_index * total_tokens + token_index) * head_dim;
                let mut dot = 0.0_f32;
                for dim_index in 0..head_dim {
                    dot += raw_keys[row_offset + dim_index] * probe_query[dim_index];
                }
                let scaled = dot * inv_sqrt_d;
                *score_slot = scaled;
                if scaled > max_score {
                    max_score = scaled;
                }
            }
            let mut weights = vec![0.0_f32; compress_ratio];
            let mut exp_sum = 0.0_f32;
            for (score_value, weight_slot) in scores.iter().zip(weights.iter_mut()) {
                let exp_val = (*score_value - max_score).exp();
                *weight_slot = exp_val;
                exp_sum += exp_val;
            }
            let out_offset = (batch_index * complete_blocks + block_index) * head_dim;
            for (sub_token, &weight_value) in weights.iter().enumerate() {
                let norm_weight = weight_value / exp_sum;
                let token_index = block_index * compress_ratio + sub_token;
                let row_offset = (batch_index * total_tokens + token_index) * head_dim;
                for dim_index in 0..head_dim {
                    pooled[out_offset + dim_index] +=
                        norm_weight * raw_keys[row_offset + dim_index];
                }
            }
        }
    }
    pooled
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_reject_invalid_shapes_dtypes_and_compress_ratios() {
    let runtime = test_runtime();
    let kernel = softmax_pool_index_keys_kernel().expect("kernel declares");
    let raw_keys = runtime.zeros(&[1, 8, 64], MlxDtype::BFloat16).expect("raw");
    let wrong_probe = runtime.zeros(&[128], MlxDtype::BFloat16).expect("probe");
    let wrong_dtype_probe = runtime.zeros(&[64], MlxDtype::Float32).expect("probe f32");
    let bad_dim_keys = runtime
        .zeros(&[1, 8, 48], MlxDtype::BFloat16)
        .expect("bad dim");
    let bad_dim_probe = runtime
        .zeros(&[48], MlxDtype::BFloat16)
        .expect("bad dim probe");
    let valid_probe = runtime
        .zeros(&[64], MlxDtype::BFloat16)
        .expect("valid probe");

    assert!(softmax_pool_index_keys(&runtime, &kernel, &raw_keys, &wrong_probe, 4).is_err());
    assert!(softmax_pool_index_keys(&runtime, &kernel, &raw_keys, &wrong_dtype_probe, 4).is_err());
    assert!(softmax_pool_index_keys(&runtime, &kernel, &bad_dim_keys, &bad_dim_probe, 4).is_err());
    assert!(softmax_pool_index_keys(&runtime, &kernel, &raw_keys, &valid_probe, 0).is_err());
    assert!(softmax_pool_index_keys(&runtime, &kernel, &raw_keys, &valid_probe, 64).is_err());
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_exclude_unfinished_trailing_tokens_and_return_empty_when_below_compress_ratio() {
    let runtime = test_runtime();
    let kernel = softmax_pool_index_keys_kernel().expect("kernel declares");
    let head_dim = 64_usize;
    let compress_ratio = 4_usize;

    let short_keys = runtime
        .zeros(&[1, 3, head_dim as i32], MlxDtype::Float32)
        .expect("short keys");
    let probe_zero = runtime
        .zeros(&[head_dim as i32], MlxDtype::Float32)
        .expect("probe");
    let empty_pooled = softmax_pool_index_keys(
        &runtime,
        &kernel,
        &short_keys,
        &probe_zero,
        compress_ratio as i32,
    )
    .expect("empty pool succeeds");
    assert_eq!(empty_pooled.shape(), vec![1, 0, head_dim as i32]);

    // Causality: 11 tokens = 2 complete blocks + 3 trailing tokens poisoned with 1e4.
    let total_tokens = 11_usize;
    let mut raw_host = deterministic_values(total_tokens * head_dim, 0.3);
    for tail_token in 8..total_tokens {
        for dim_index in 0..head_dim {
            raw_host[tail_token * head_dim + dim_index] = 10_000.0;
        }
    }
    let probe_host = deterministic_values(head_dim, 1.1);
    let raw_mlx = runtime
        .array_from_f32(&raw_host, &[1, total_tokens as i32, head_dim as i32])
        .expect("raw mlx");
    let probe_mlx = runtime
        .array_from_f32(&probe_host, &[head_dim as i32])
        .expect("probe mlx");

    let gpu_pooled = softmax_pool_index_keys(
        &runtime,
        &kernel,
        &raw_mlx,
        &probe_mlx,
        compress_ratio as i32,
    )
    .expect("gpu pool succeeds");
    assert_eq!(gpu_pooled.shape(), vec![1, 2, head_dim as i32]);
    let gpu_host = runtime
        .array_to_vec_f32(&gpu_pooled)
        .expect("read gpu output");
    let expected = host_softmax_pool_reference(
        &raw_host,
        &probe_host,
        1,
        total_tokens,
        head_dim,
        compress_ratio,
    );
    let diff = max_abs_diff(&gpu_host, &expected);
    assert!(
        diff < 1e-5,
        "unfinished tail tokens leaked or math drifted: max_diff={diff}"
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_fp32_reference_across_bf16_fp16_and_fp32_shapes() {
    let runtime = test_runtime();
    let kernel = softmax_pool_index_keys_kernel().expect("kernel declares");
    let cases = [
        (
            2_usize,
            16_usize,
            64_usize,
            4_usize,
            MlxDtype::Float32,
            1e-5_f32,
        ),
        (1, 35, 128, 4, MlxDtype::BFloat16, 2e-2),
        (1, 32, 128, 16, MlxDtype::BFloat16, 2e-2),
        (1, 20, 256, 4, MlxDtype::BFloat16, 2e-2),
        (1, 24, 128, 4, MlxDtype::Float16, 5e-3),
    ];

    for (batch_size, total_tokens, head_dim, compress_ratio, dtype, max_tolerance) in cases {
        let (raw_array, raw_roundtrip) = cast_deterministic_array(
            &runtime,
            &[batch_size as i32, total_tokens as i32, head_dim as i32],
            0.7,
            dtype,
        );
        let (probe_array, probe_roundtrip) =
            cast_deterministic_array(&runtime, &[head_dim as i32], 2.3, dtype);

        let gpu_pooled = softmax_pool_index_keys(
            &runtime,
            &kernel,
            &raw_array,
            &probe_array,
            compress_ratio as i32,
        )
        .expect("gpu softmax pool");
        let gpu_f32 = runtime
            .array_to_vec_f32(
                &runtime
                    .astype(&gpu_pooled, MlxDtype::Float32)
                    .expect("out f32"),
            )
            .expect("gpu host");
        let expected = host_softmax_pool_reference(
            &raw_roundtrip,
            &probe_roundtrip,
            batch_size,
            total_tokens,
            head_dim,
            compress_ratio,
        );
        assert_eq!(gpu_f32.len(), expected.len());
        let diff = max_abs_diff(&gpu_f32, &expected);
        assert!(
            diff <= max_tolerance,
            "softmax pool mismatch for dtype={dtype:?} D={head_dim} C={compress_ratio}: max_diff={diff} > {max_tolerance}"
        );
    }
}
