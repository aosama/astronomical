use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{COARSE_CANDIDATE_COUNT, CoarseDraftLmHead};
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;

fn test_runtime() -> MlxRuntime {
    let limits = MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1_048_576).expect("valid limits");
    MlxRuntime::initialize(limits).expect("MLX runtime initializes")
}

fn synthetic_quantized_head(
    runtime: &MlxRuntime,
    rows: i32,
    cols: i32,
    bits: i32,
) -> Qwen3_5DenseProjection {
    let mut values = Vec::with_capacity((rows * cols) as usize);
    for row_index in 0..rows {
        for col_index in 0..cols {
            let phase = (row_index as f32 * 0.13) + (col_index as f32 * 0.07);
            values.push(phase.sin() * 0.5);
        }
    }
    let dense = runtime
        .astype(
            &runtime.array_from_f32(&values, &[rows, cols]).unwrap(),
            MlxDtype::BFloat16,
        )
        .unwrap();
    let (packed_weight, quantization_scales, quantization_biases) =
        runtime.quantize_affine(&dense, 64, bits).unwrap();
    Qwen3_5DenseProjection::named(
        "test.lm_head",
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_group_size: 64,
            quantization_bits: bits,
        },
    )
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_exact_top_candidate_logits_for_6bit_output_head() {
    let runtime = test_runtime();
    let exact_head = synthetic_quantized_head(&runtime, 256, 128, 6);
    let coarse = CoarseDraftLmHead::build_with_minimum_rows(&runtime, &exact_head, 64)
        .expect("coarse head builds")
        .expect("6-bit head is eligible");
    assert!(coarse.payload_byte_count > 0);

    let mut hidden_values = vec![0.0_f32; 128];
    for (col_index, slot) in hidden_values.iter_mut().enumerate() {
        *slot = ((col_index as f32 * 0.07) + 17.0 * 0.13).sin();
    }
    let hidden = runtime
        .astype(
            &runtime
                .array_from_f32(&hidden_values, &[1, 1, 128])
                .unwrap(),
            MlxDtype::BFloat16,
        )
        .unwrap();

    let scored = coarse
        .score_exact_candidates(&runtime, &hidden, &exact_head)
        .expect("coarse scoring runs")
        .expect("exact head supports rescoring");
    runtime
        .evaluate_arrays(&[&scored.logits, &scored.candidate_token_ids])
        .unwrap();
    let candidate_ids = scored.candidate_token_ids.to_vec_u32().unwrap();
    let candidate_logits = scored.logits.to_vec_f32().unwrap();
    assert_eq!(candidate_ids.len(), COARSE_CANDIDATE_COUNT as usize);

    let full_exact = runtime
        .astype(
            &exact_head
                .bound()
                .unwrap()
                .as_quantized()
                .unwrap()
                .quantized_matmul_transposed(&runtime, &hidden)
                .unwrap(),
            MlxDtype::Float32,
        )
        .unwrap();
    runtime.evaluate_arrays(&[&full_exact]).unwrap();
    let full_logits = full_exact.to_vec_f32().unwrap();
    for (candidate_id, rescored_logit) in candidate_ids.iter().zip(candidate_logits.iter()) {
        let exact_logit = full_logits[*candidate_id as usize];
        assert!(
            (rescored_logit - exact_logit).abs() <= 1e-4,
            "rescored logit {rescored_logit} diverged from exact {exact_logit} for token {candidate_id}"
        );
    }
    let exact_top_id = full_logits
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index as u32)
        .unwrap();
    assert!(
        candidate_ids.contains(&exact_top_id),
        "exact argmax {exact_top_id} should appear in top-32 coarse candidates"
    );
}

#[test]
#[file_serial]
fn should_skip_coarse_head_for_4bit_or_small_vocabulary() {
    let runtime = test_runtime();
    let four_bit_head = synthetic_quantized_head(&runtime, 128, 128, 4);
    assert!(
        CoarseDraftLmHead::build_with_minimum_rows(&runtime, &four_bit_head, 64)
            .unwrap()
            .is_none(),
        "4-bit head should not build a 3-bit coarse copy"
    );

    let small_six_bit_head = synthetic_quantized_head(&runtime, 128, 128, 6);
    assert!(
        CoarseDraftLmHead::build(&runtime, &small_six_bit_head)
            .unwrap()
            .is_none(),
        "small vocabulary below production threshold should skip coarse copy"
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_handle_vocabulary_smaller_than_candidate_count_boundary() {
    let runtime = test_runtime();
    let tiny_head = synthetic_quantized_head(&runtime, 16, 128, 8);
    let coarse = CoarseDraftLmHead::build_with_minimum_rows(&runtime, &tiny_head, 16)
        .unwrap()
        .expect("8-bit head builds at minimum row boundary");
    let hidden = runtime
        .astype(
            &runtime
                .array_from_f32(&vec![0.25_f32; 128], &[1, 1, 128])
                .unwrap(),
            MlxDtype::BFloat16,
        )
        .unwrap();
    let scored = coarse
        .score_exact_candidates(&runtime, &hidden, &tiny_head)
        .unwrap()
        .unwrap();
    runtime
        .evaluate_arrays(&[&scored.logits, &scored.candidate_token_ids])
        .unwrap();
    assert_eq!(scored.candidate_token_ids.to_vec_u32().unwrap().len(), 16);
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_support_unquantized_head_and_reject_fused_into_parent() {
    let runtime = test_runtime();
    let mut values = Vec::with_capacity(64 * 128);
    for row_index in 0..64 {
        for column_index in 0..128 {
            values.push(((row_index as f32 * 0.11) + (column_index as f32 * 0.05)).cos() * 0.4);
        }
    }
    let dense = runtime
        .astype(
            &runtime.array_from_f32(&values, &[64, 128]).unwrap(),
            MlxDtype::BFloat16,
        )
        .unwrap();
    let exact_head = Qwen3_5DenseProjection::named(
        "test.dense_lm_head",
        Qwen3_5AffineWeights::Unquantized { weight: dense },
    );
    let coarse = CoarseDraftLmHead::build_with_minimum_rows(&runtime, &exact_head, 64)
        .unwrap()
        .expect("unquantized head builds coarse copy");
    let hidden = runtime
        .astype(
            &runtime
                .array_from_f32(&vec![0.3_f32; 128], &[1, 1, 128])
                .unwrap(),
            MlxDtype::BFloat16,
        )
        .unwrap();
    let scored = coarse
        .score_exact_candidates(&runtime, &hidden, &exact_head)
        .unwrap()
        .expect("unquantized head rescores candidates");
    runtime
        .evaluate_arrays(&[&scored.logits, &scored.candidate_token_ids])
        .unwrap();
    assert_eq!(
        scored.candidate_token_ids.to_vec_u32().unwrap().len(),
        COARSE_CANDIDATE_COUNT as usize
    );

    let fused_into_parent = Qwen3_5DenseProjection {
        module_name: "test.fused".to_owned(),
        storage: crate::qwen3_5_core::model_math::dense_projection::Qwen3_5ProjectionStorage::FusedIntoParent,
    };
    assert!(
        CoarseDraftLmHead::build_with_minimum_rows(&runtime, &fused_into_parent, 1)
            .unwrap()
            .is_none()
    );
    assert!(
        coarse
            .score_exact_candidates(&runtime, &hidden, &fused_into_parent)
            .unwrap()
            .is_none()
    );
}
