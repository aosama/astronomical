//! The top-k kernel against a full sort on the host.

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

/// Each row's `kept_count` best `(token_id, value)` pairs by a host sort:
/// highest logit first, the lower id first among equal logits.
fn host_top_k(values: &[f32], vocabulary_size: usize, kept_count: usize) -> (Vec<u32>, Vec<f32>) {
    let mut expected_ids = Vec::new();
    let mut expected_values = Vec::new();
    for row in values.chunks(vocabulary_size) {
        let mut order: Vec<usize> = (0..vocabulary_size).collect();
        order.sort_by(|left, right| row[*right].total_cmp(&row[*left]).then(left.cmp(right)));
        for &token in &order[..kept_count] {
            expected_ids.push(token as u32);
            expected_values.push(row[token]);
        }
    }
    (expected_ids, expected_values)
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_find_each_rows_best_tokens_and_values_in_order_as_a_full_sort_does() {
    let runtime = test_runtime();
    let key = runtime.random_key(3).expect("a key builds");
    // A real vocabulary width with bf16 logits, which tie often.
    for (row_count, vocabulary_size, kept_count) in [
        (16, 248_320, 20),
        (16, 248_320, 40),
        (16, 248_320, 64),
        (7, 248_320, 16),
        (7, 248_320, 40),
        (7, 248_320, 64),
        (2, 248_320, 20),
        (2, 248_320, 64),
        (1, 248_320, 40),
        (1, 248_320, 64),
        (4, 248_320, 16),
        (3, 33_792, 16),
        (3, 4_096, 32),
        (3, 4_096, 64),
        (2, 50, 1),
        (2, 64, 64),
    ] {
        let logits = runtime
            .random_normal(
                &[1, row_count, vocabulary_size],
                MlxDtype::BFloat16,
                0.0,
                3.0,
                &key,
            )
            .expect("logits build");
        let (token_ids, top_values) =
            vocabulary_top_k_with_values(&runtime, &logits, kept_count).expect("the kernel runs");
        let host_values = runtime
            .array_to_vec_f32(&runtime.astype(&logits, MlxDtype::Float32).expect("widen"))
            .expect("logits read back");
        let (expected_ids, expected_values) =
            host_top_k(&host_values, vocabulary_size as usize, kept_count as usize);
        assert_eq!(
            token_ids.to_vec_u32().expect("ids read back"),
            expected_ids,
            "{row_count} rows of {vocabulary_size}, top {kept_count}"
        );
        assert_eq!(
            top_values.to_vec_f32().expect("values read back"),
            expected_values,
            "values for {row_count} rows of {vocabulary_size}, top {kept_count}"
        );
    }
    // Boundary cases: vocabulary_size == kept_count, Float16/Float32, all-equal ties.
    for dtype in [MlxDtype::BFloat16, MlxDtype::Float16, MlxDtype::Float32] {
        let exact_width = runtime
            .random_normal(&[1, 3, 16], dtype, 0.0, 2.0, &key)
            .expect("exact width logits");
        let (ids, vals) =
            vocabulary_top_k_with_values(&runtime, &exact_width, 16).expect("exact width runs");
        let host = runtime
            .array_to_vec_f32(
                &runtime
                    .astype(&exact_width, MlxDtype::Float32)
                    .expect("widen"),
            )
            .expect("read");
        let (expected_ids, expected_values) = host_top_k(&host, 16, 16);
        assert_eq!(ids.to_vec_u32().expect("ids"), expected_ids);
        assert_eq!(vals.to_vec_f32().expect("vals"), expected_values);
    }
    let tied_logits = runtime
        .zeros(&[1, 4, 8_192], MlxDtype::BFloat16)
        .expect("tied logits");
    let (tied_ids, tied_vals) =
        vocabulary_top_k_with_values(&runtime, &tied_logits, 8).expect("tied runs");
    let expected_tied: Vec<u32> = (0..4).flat_map(|_| 0..8_u32).collect();
    assert_eq!(tied_ids.to_vec_u32().expect("tied ids"), expected_tied);
    assert_eq!(
        tied_vals.to_vec_f32().expect("tied vals"),
        vec![0.0_f32; 32]
    );
}

fn assert_fused_logsumexp_matches_host(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    row_count: i32,
    vocabulary_size: i32,
    kept_count: i32,
) {
    let fused = vocabulary_top_k_with_values_and_logsumexp(runtime, logits, kept_count)
        .expect("fused top-k + logsumexp runs");
    let host_logits = runtime
        .array_to_vec_f32(&runtime.astype(logits, MlxDtype::Float32).expect("widen"))
        .expect("logits read back");
    let actual_ids = fused.token_ids.to_vec_u32().expect("ids");
    let actual_probabilities = fused
        .full_vocabulary_probabilities
        .to_vec_f32()
        .expect("probabilities");
    let actual_logsumexp = fused.row_logsumexp.to_vec_f32().expect("logsumexp");
    let vocab_width = vocabulary_size as usize;
    let kept_width = kept_count as usize;
    for row_index in 0..row_count as usize {
        let row_logits = &host_logits[row_index * vocab_width..(row_index + 1) * vocab_width];
        let row_maximum = row_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f64 = row_logits
            .iter()
            .map(|&logit| f64::from(logit - row_maximum).exp())
            .sum();
        let expected_logsumexp = f64::from(row_maximum) + sum_exp.ln();
        assert!(
            (f64::from(actual_logsumexp[row_index]) - expected_logsumexp).abs() <= 1e-3,
            "row {row_index} logsumexp mismatch: {} vs {expected_logsumexp}",
            actual_logsumexp[row_index]
        );
        for slot_index in 0..kept_width {
            let token_id = actual_ids[row_index * kept_width + slot_index] as usize;
            let expected_probability =
                (f64::from(row_logits[token_id]) - expected_logsumexp).exp() as f32;
            let actual_probability = actual_probabilities[row_index * kept_width + slot_index];
            assert!(
                (actual_probability - expected_probability).abs()
                    <= expected_probability.max(1e-6) * 2e-3,
                "row {row_index} slot {slot_index}: {actual_probability} vs {expected_probability}"
            );
        }
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_full_vocabulary_float32_softmax_and_logsumexp_across_dtypes() {
    let runtime = test_runtime();
    let random_key = runtime.random_key(9).expect("a key builds");
    for (io_dtype, row_count, vocabulary_size, kept_count) in [
        (MlxDtype::BFloat16, 1, 248_320, 1),
        (MlxDtype::BFloat16, 1, 248_320, 40),
        (MlxDtype::BFloat16, 1, 248_320, 64),
        (MlxDtype::BFloat16, 2, 248_320, 20),
        (MlxDtype::BFloat16, 16, 248_320, 20),
        (MlxDtype::BFloat16, 16, 248_320, 64),
        (MlxDtype::Float16, 4, 65_536, 16),
        (MlxDtype::Float16, 4, 65_536, 40),
        (MlxDtype::Float32, 4, 65_536, 32),
        (MlxDtype::Float32, 4, 65_536, 64),
    ] {
        let logits = runtime
            .random_normal(
                &[1, row_count, vocabulary_size],
                io_dtype,
                0.0,
                3.0,
                &random_key,
            )
            .expect("logits build");
        assert_fused_logsumexp_matches_host(
            &runtime,
            &logits,
            row_count,
            vocabulary_size,
            kept_count,
        );
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_handle_extreme_and_negative_infinity_logits_in_fused_logsumexp() {
    let runtime = test_runtime();
    // Extreme finite logits (+1e4 and -1e4) must not overflow or produce NaN.
    let extreme_logits = runtime
        .array_from_f32(&[-10_000.0_f32, 10_000.0, 9_999.0, -10_000.0], &[1, 1, 4])
        .expect("extreme logits");
    let fused_extreme =
        vocabulary_top_k_with_values_and_logsumexp(&runtime, &extreme_logits, 2).expect("extreme");
    let extreme_probabilities = fused_extreme
        .full_vocabulary_probabilities
        .to_vec_f32()
        .expect("probabilities");
    let extreme_logsumexp = fused_extreme.row_logsumexp.to_vec_f32().expect("logsumexp");
    assert!(extreme_logsumexp[0].is_finite());
    assert!(
        extreme_probabilities
            .iter()
            .all(|probability| probability.is_finite()
                && *probability >= 0.0
                && *probability <= 1.0)
    );
    let expected_top_probability = 1.0_f32 / (1.0_f32 + (-1.0_f32).exp());
    assert!((extreme_probabilities[0] - expected_top_probability).abs() < 1e-5);

    // Chunked boundary: one all-`-inf` row and one mixed `-inf` + finite row
    // spanning multiple chunks (`V = 65_536`, `rows = 2`).
    let vocab_width = 65_536usize;
    let mut mixed_host = vec![f32::NEG_INFINITY; 2 * vocab_width];
    mixed_host[vocab_width + 17] = 2.0;
    mixed_host[vocab_width + vocab_width - 5] = 2.0;
    let mixed_logits = runtime
        .array_from_f32(&mixed_host, &[1, 2, vocab_width as i32])
        .expect("mixed logits");
    let fused_mixed =
        vocabulary_top_k_with_values_and_logsumexp(&runtime, &mixed_logits, 2).expect("mixed");
    let mixed_probabilities = fused_mixed
        .full_vocabulary_probabilities
        .to_vec_f32()
        .expect("mixed probs");
    let mixed_logsumexp = fused_mixed.row_logsumexp.to_vec_f32().expect("mixed lse");
    assert_eq!(mixed_logsumexp[0], f32::NEG_INFINITY);
    assert_eq!(&mixed_probabilities[0..2], &[0.0_f32, 0.0_f32]);
    assert!((mixed_probabilities[2] - 0.5_f32).abs() < 1e-5);
    assert!((mixed_probabilities[3] - 0.5_f32).abs() < 1e-5);
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_host_sort_when_more_than_512_candidates_exceed_the_threshold() {
    let runtime = test_runtime();
    // Exercise the adversarial >512-survivor O(1)-register fallback on both
    // the single-pass (`V = 8_000`, `C = 1`) and chunked (`V = 16_384`, `C = 4`,
    // chunk 0 holds 768 elevated tokens in threads 0..48) paths at `K = 64`.
    for (vocabulary_size, elevated_stride_count, elevated_lane_count) in [
        (8_000usize, 31usize, 32usize),
        (16_384usize, 16usize, 48usize),
    ] {
        let mut host_logits = vec![-5.0_f32; vocabulary_size];
        for stride_index in 0..elevated_stride_count {
            for thread_lane in 0..elevated_lane_count {
                let token_index = stride_index * 256 + thread_lane;
                host_logits[token_index] = 10.0 + (token_index as f32) * 0.001;
            }
        }
        let logits = runtime
            .array_from_f32(&host_logits, &[1, 1, vocabulary_size as i32])
            .expect("adversarial logits build");
        let (token_ids, values) =
            vocabulary_top_k_with_values(&runtime, &logits, 64).expect("overflow fallback runs");
        let (expected_ids, expected_values) = host_top_k(&host_logits, vocabulary_size, 64);
        assert_eq!(token_ids.to_vec_u32().expect("ids"), expected_ids);
        assert_eq!(values.to_vec_f32().expect("values"), expected_values);
    }
}

#[test]
#[file_serial]
fn should_refuse_more_than_64_tokens_a_row_or_none() {
    let runtime = test_runtime();
    let logits = runtime
        .zeros(&[1, 2, 100], MlxDtype::BFloat16)
        .expect("logits build");
    assert!(vocabulary_top_k(&runtime, &logits, 65).is_err());
    assert!(vocabulary_top_k(&runtime, &logits, 0).is_err());
    assert!(vocabulary_top_k_with_values(&runtime, &logits, 65).is_err());
    assert!(vocabulary_top_k_with_values(&runtime, &logits, 0).is_err());
    assert!(vocabulary_top_k_with_values_and_logsumexp(&runtime, &logits, 65).is_err());
    assert!(vocabulary_top_k_with_values_and_logsumexp(&runtime, &logits, 0).is_err());
    let empty_rows = runtime
        .zeros(&[1, 0, 100], MlxDtype::BFloat16)
        .expect("empty rows");
    assert!(vocabulary_top_k_with_values(&runtime, &empty_rows, 4).is_err());
    assert!(vocabulary_top_k_with_values_and_logsumexp(&runtime, &empty_rows, 4).is_err());
    let narrow_vocab = runtime
        .zeros(&[1, 2, 7], MlxDtype::BFloat16)
        .expect("narrow vocab");
    assert!(vocabulary_top_k_with_values(&runtime, &narrow_vocab, 8).is_err());
    assert!(vocabulary_top_k_with_values_and_logsumexp(&runtime, &narrow_vocab, 8).is_err());
    let wrong_batch = runtime
        .zeros(&[2, 2, 100], MlxDtype::BFloat16)
        .expect("wrong batch");
    assert!(vocabulary_top_k_with_values(&runtime, &wrong_batch, 4).is_err());
    assert!(vocabulary_top_k_with_values_and_logsumexp(&runtime, &wrong_batch, 4).is_err());
}
