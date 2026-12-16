//! The top-k kernel against a full sort on the host.

use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{vocabulary_top_k, vocabulary_top_k_with_values};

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
        (7, 248_320, 16),
        (2, 248_320, 20),
        (4, 248_320, 16),
        (3, 33_792, 16),
        (3, 4_096, 32),
        (2, 50, 1),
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

#[test]
#[file_serial]
fn should_refuse_more_than_32_tokens_a_row_or_none() {
    let runtime = test_runtime();
    let logits = runtime
        .zeros(&[1, 2, 100], MlxDtype::BFloat16)
        .expect("logits build");
    assert!(vocabulary_top_k(&runtime, &logits, 33).is_err());
    assert!(vocabulary_top_k(&runtime, &logits, 0).is_err());
    assert!(vocabulary_top_k_with_values(&runtime, &logits, 33).is_err());
    assert!(vocabulary_top_k_with_values(&runtime, &logits, 0).is_err());
    let empty_rows = runtime
        .zeros(&[1, 0, 100], MlxDtype::BFloat16)
        .expect("empty rows");
    assert!(vocabulary_top_k_with_values(&runtime, &empty_rows, 4).is_err());
    let narrow_vocab = runtime
        .zeros(&[1, 2, 7], MlxDtype::BFloat16)
        .expect("narrow vocab");
    assert!(vocabulary_top_k_with_values(&runtime, &narrow_vocab, 8).is_err());
    let wrong_batch = runtime
        .zeros(&[2, 2, 100], MlxDtype::BFloat16)
        .expect("wrong batch");
    assert!(vocabulary_top_k_with_values(&runtime, &wrong_batch, 4).is_err());
}
