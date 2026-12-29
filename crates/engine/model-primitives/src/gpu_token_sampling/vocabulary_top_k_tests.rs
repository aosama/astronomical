//! The top-k and fused logsumexp GPU kernels against a host selection oracle.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    vocabulary_top_k, vocabulary_top_k_with_values, vocabulary_top_k_with_values_and_logsumexp,
};

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(1024 * 1024 * 1024, 256 * 1024 * 1024)
            .expect("the top-k test memory limits are valid"),
    )
    .expect("the direct MLX runtime initializes")
}

fn compare_tokens(row: &[f32], left: usize, right: usize) -> std::cmp::Ordering {
    row[right].total_cmp(&row[left]).then(left.cmp(&right))
}

/// Each row's `kept_count` best `(token_id, value)` pairs using linear-time
/// `select_nth_unstable_by` partitioning so debug-profile tests do not spend
/// seconds full-sorting 248,320-wide vocabularies while holding `#[file_serial]`.
fn host_top_k(values: &[f32], vocabulary_size: usize, kept_count: usize) -> (Vec<u32>, Vec<f32>) {
    let mut expected_ids = Vec::with_capacity((values.len() / vocabulary_size) * kept_count);
    let mut expected_values = Vec::with_capacity(expected_ids.capacity());
    for row in values.chunks(vocabulary_size) {
        let mut order: Vec<usize> = (0..vocabulary_size).collect();
        if kept_count < vocabulary_size {
            order.select_nth_unstable_by(kept_count - 1, |&left, &right| {
                compare_tokens(row, left, right)
            });
        }
        order[..kept_count].sort_by(|&left, &right| compare_tokens(row, left, right));
        for &token in &order[..kept_count] {
            expected_ids.push(token as u32);
            expected_values.push(row[token]);
        }
    }
    (expected_ids, expected_values)
}

fn assert_top_k_matches_host(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    vocabulary_size: usize,
    kept_count: i32,
) {
    let (token_ids, top_values) =
        vocabulary_top_k_with_values(runtime, logits, kept_count).expect("the kernel runs");
    let host_values = runtime
        .array_to_vec_f32(&runtime.astype(logits, MlxDtype::Float32).expect("widen"))
        .expect("logits read back");
    let (expected_ids, expected_values) =
        host_top_k(&host_values, vocabulary_size, kept_count as usize);
    assert_eq!(token_ids.to_vec_u32().expect("ids"), expected_ids);
    assert_eq!(top_values.to_vec_f32().expect("values"), expected_values);
}

fn assert_top_k_exactness_and_overflow(runtime: &MlxRuntime) {
    let key = runtime.random_key(3).expect("a key builds");
    // Full 248,320 multi-chunk, single-row odd K, single-chunk, K=1, and V==K boundaries.
    for (dtype, row_count, vocabulary_size, kept_count) in [
        (MlxDtype::BFloat16, 4, 248_320, 64),
        (MlxDtype::BFloat16, 1, 248_320, 40),
        (MlxDtype::Float16, 3, 4_096, 32),
        (MlxDtype::Float32, 2, 64, 64),
        (MlxDtype::BFloat16, 2, 50, 1),
    ] {
        let logits = runtime
            .random_normal(&[1, row_count, vocabulary_size], dtype, 0.0, 3.0, &key)
            .expect("logits build");
        assert_top_k_matches_host(runtime, &logits, vocabulary_size as usize, kept_count);
    }

    // All-equal ties must break strictly toward lower token IDs.
    let tied_logits = runtime
        .zeros(&[1, 2, 8_192], MlxDtype::BFloat16)
        .expect("tied logits");
    let (tied_ids, _) = vocabulary_top_k_with_values(runtime, &tied_logits, 8).expect("tied runs");
    let expected_tied: Vec<u32> = (0..2).flat_map(|_| 0..8_u32).collect();
    assert_eq!(tied_ids.to_vec_u32().expect("tied ids"), expected_tied);

    // Adversarial >512-survivor O(1)-register overflow fallback on chunked V = 16,384.
    let mut overflow_host = vec![-5.0_f32; 16_384];
    for stride_index in 0..16usize {
        for thread_lane in 0..48usize {
            let token_index = stride_index * 256 + thread_lane;
            overflow_host[token_index] = 10.0 + (token_index as f32) * 0.001;
        }
    }
    let overflow_logits = runtime
        .array_from_f32(&overflow_host, &[1, 1, 16_384])
        .expect("overflow logits");
    assert_top_k_matches_host(runtime, &overflow_logits, 16_384, 64);
}

fn assert_fused_logsumexp_and_extremes(runtime: &MlxRuntime) {
    let key = runtime.random_key(9).expect("a key builds");
    for (dtype, row_count, vocabulary_size, kept_count) in [
        (MlxDtype::BFloat16, 2, 248_320, 40),
        (MlxDtype::Float16, 2, 65_536, 16),
        (MlxDtype::Float32, 2, 4_096, 32),
    ] {
        let logits = runtime
            .random_normal(&[1, row_count, vocabulary_size], dtype, 0.0, 3.0, &key)
            .expect("logits build");
        let fused = vocabulary_top_k_with_values_and_logsumexp(runtime, &logits, kept_count)
            .expect("fused top-k + logsumexp runs");
        let host_logits = runtime
            .array_to_vec_f32(&runtime.astype(&logits, MlxDtype::Float32).expect("widen"))
            .expect("read");
        let actual_ids = fused.token_ids.to_vec_u32().expect("ids");
        let actual_probs = fused.full_vocabulary_probabilities.to_vec_f32().expect("p");
        let actual_lse = fused.row_logsumexp.to_vec_f32().expect("lse");
        for row_index in 0..row_count as usize {
            let row_slice = &host_logits
                [row_index * vocabulary_size as usize..(row_index + 1) * vocabulary_size as usize];
            let max_val = row_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f64 = row_slice
                .iter()
                .map(|&logit| f64::from(logit - max_val).exp())
                .sum();
            let expected_lse = f64::from(max_val) + sum_exp.ln();
            assert!((f64::from(actual_lse[row_index]) - expected_lse).abs() <= 1e-3);
            let top_id = actual_ids[row_index * kept_count as usize] as usize;
            let expected_top_prob = (f64::from(row_slice[top_id]) - expected_lse).exp() as f32;
            assert!(
                (actual_probs[row_index * kept_count as usize] - expected_top_prob).abs()
                    <= expected_top_prob.max(1e-6) * 2e-3
            );
        }
    }

    // Extreme finite logits and all-`-inf` row boundaries.
    let extreme = runtime
        .array_from_f32(
            &[
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                -10_000.0,
                10_000.0,
                9_999.0,
                -10_000.0,
            ],
            &[1, 2, 4],
        )
        .expect("extreme");
    let fused_extreme =
        vocabulary_top_k_with_values_and_logsumexp(runtime, &extreme, 2).expect("extreme runs");
    let probs = fused_extreme
        .full_vocabulary_probabilities
        .to_vec_f32()
        .expect("probs");
    let lse = fused_extreme.row_logsumexp.to_vec_f32().expect("lse");
    assert_eq!(lse[0], f32::NEG_INFINITY);
    assert_eq!(&probs[0..2], &[0.0_f32, 0.0_f32]);
    let expected_top = 1.0_f32 / (1.0_f32 + (-1.0_f32).exp());
    assert!((probs[2] - expected_top).abs() < 1e-5);
}

fn assert_top_k_refusals(runtime: &MlxRuntime) {
    let logits = runtime
        .zeros(&[1, 2, 100], MlxDtype::BFloat16)
        .expect("logits");
    for bad_k in [0, 65] {
        assert!(vocabulary_top_k(runtime, &logits, bad_k).is_err());
        assert!(vocabulary_top_k_with_values(runtime, &logits, bad_k).is_err());
        assert!(vocabulary_top_k_with_values_and_logsumexp(runtime, &logits, bad_k).is_err());
    }
    for bad_shape in [[1, 0, 100], [1, 2, 3], [2, 2, 100]] {
        let invalid = runtime
            .zeros(&bad_shape, MlxDtype::BFloat16)
            .expect("invalid shape");
        assert!(vocabulary_top_k_with_values(runtime, &invalid, 4).is_err());
        assert!(vocabulary_top_k_with_values_and_logsumexp(runtime, &invalid, 4).is_err());
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_host_top_k_and_logsumexp_and_refuse_invalid_shapes() {
    let runtime = test_runtime();
    assert_top_k_exactness_and_overflow(&runtime);
    assert_fused_logsumexp_and_extremes(&runtime);
    assert_top_k_refusals(&runtime);
}
