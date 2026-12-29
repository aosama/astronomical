//! Unit tests for grouping question sequences into bounded forward passes.

use super::{
    LAYA_SERVING_PADDED_TOKENS_PER_PASS, pass_exceeds_budget, plan_forward_passes,
    recomputation_threshold_tokens, training_tokens_per_pass,
};

const GIGABYTE: usize = 1 << 30;
/// Laya's measured activation cost per padded token.
const LAYA_BYTES_PER_TOKEN: usize = 3_800_000;
const CLEF_BYTES_PER_TOKEN: usize = 17_000_000;

fn covered_indices(forward_passes: &[Vec<usize>]) -> Vec<usize> {
    let mut covered_indices = Vec::new();
    for forward_pass in forward_passes {
        covered_indices.extend_from_slice(forward_pass);
    }
    covered_indices.sort_unstable();
    covered_indices
}

#[test]
fn should_group_sequences_by_length_into_bounded_passes_and_isolate_overbudget_sequences() {
    assert!(plan_forward_passes(&[], LAYA_SERVING_PADDED_TOKENS_PER_PASS).is_empty());

    let single_pass = plan_forward_passes(&[10, 30, 20], 100);
    assert_eq!(single_pass.len(), 1);
    assert_eq!(covered_indices(&single_pass), [0, 1, 2]);

    // Four 25-token sequences fill 100 padded tokens; one 26-token sequence pushes to 104.
    assert_eq!(plan_forward_passes(&[25, 25, 25, 25], 100).len(), 1);
    assert_eq!(
        plan_forward_passes(&[25, 25, 25, 26], 100),
        [vec![0, 1, 2], vec![3]]
    );
    assert_eq!(
        plan_forward_passes(&[90, 10, 95, 12], 200),
        [vec![1, 3], vec![0, 2]]
    );
    assert_eq!(plan_forward_passes(&[500, 10], 100), [vec![1], vec![0]]);

    let sequence_lengths: Vec<usize> = (0..257)
        .map(|sequence_index| 1 + (sequence_index * 37) % 512)
        .collect();
    let planned_passes =
        plan_forward_passes(&sequence_lengths, LAYA_SERVING_PADDED_TOKENS_PER_PASS);
    let expected_indices: Vec<usize> = (0..257).collect();
    assert_eq!(covered_indices(&planned_passes), expected_indices);
    for forward_pass in &planned_passes {
        let longest_length = forward_pass
            .iter()
            .map(|&sequence_index| sequence_lengths[sequence_index])
            .max()
            .unwrap_or(0);
        assert!(longest_length * forward_pass.len() <= LAYA_SERVING_PADDED_TOKENS_PER_PASS);
    }
}

#[test]
fn should_detect_overbudget_passes_only_when_padded_product_exceeds_budget() {
    assert!(!pass_exceeds_budget(&[0], &[580], 580));
    assert!(pass_exceeds_budget(&[0], &[900], 580));
    assert!(!pass_exceeds_budget(&[0, 1], &[100, 290], 580));
    assert!(pass_exceeds_budget(&[0, 1], &[100, 291], 580));

    let sequence_lengths = [120, 900, 130, 140];
    for forward_pass in plan_forward_passes(&sequence_lengths, 580) {
        if pass_exceeds_budget(&forward_pass, &sequence_lengths, 580) {
            assert_eq!(forward_pass.len(), 1);
            assert_eq!(sequence_lengths[forward_pass[0]], 900);
        }
    }
}

#[test]
fn should_scale_training_micro_batches_and_recomputation_thresholds_with_memory_limits() {
    // Roomy 48 GB Mac (~35 GB runtime limit) and zero per-token cost reach the 1,024-token ceiling.
    assert_eq!(
        training_tokens_per_pass(35 * GIGABYTE, LAYA_BYTES_PER_TOKEN),
        1_024
    );
    assert_eq!(training_tokens_per_pass(GIGABYTE, 0), 1_024);

    // An 8 GB Mac (~5 GB runtime limit) shrinks Laya's batch inside one quarter of the limit.
    let small_mac_tokens = training_tokens_per_pass(5 * GIGABYTE, LAYA_BYTES_PER_TOKEN);
    assert!(small_mac_tokens < 400, "{small_mac_tokens}");
    assert!(small_mac_tokens * LAYA_BYTES_PER_TOKEN <= 5 * GIGABYTE / 4);

    // Clef's 9B (~17 MB per token) takes smaller passes than Laya on the same 35 GB ceiling.
    let clef_tokens = training_tokens_per_pass(35 * GIGABYTE, CLEF_BYTES_PER_TOKEN);
    assert!((512..1_024).contains(&clef_tokens), "{clef_tokens}");

    // Tiny or zero limits never drop below one 128-token question.
    assert_eq!(training_tokens_per_pass(0, LAYA_BYTES_PER_TOKEN), 128);
    assert_eq!(
        training_tokens_per_pass(GIGABYTE / 8, LAYA_BYTES_PER_TOKEN),
        128
    );

    let batching_budget = training_tokens_per_pass(36 * GIGABYTE, CLEF_BYTES_PER_TOKEN);
    let threshold = recomputation_threshold_tokens(36 * GIGABYTE, CLEF_BYTES_PER_TOKEN);
    assert_eq!(threshold, 1_136);
    assert!(threshold >= 2 * batching_budget - 1);
    assert_eq!(recomputation_threshold_tokens(1, CLEF_BYTES_PER_TOKEN), 128);
}
