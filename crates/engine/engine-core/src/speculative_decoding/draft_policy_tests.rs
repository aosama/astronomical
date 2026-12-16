use super::draft_policy::{
    DENSE_COMPACT_BLOCK_ROWS, DENSE_WIDE_BLOCK_ROWS, DenseBlockWidener, DraftPolicy,
    DraftTargetCostProfile,
};

#[test]
fn should_select_wide_chain_on_high_confidence_resident_moe() {
    let mut policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    policy.seed_baseline_step_ms(14.0);
    let high_confidences = [0.95f32; 7];
    let decision = policy.select_chain_verify_rows(&[1, 4, 6, 8], &high_confidences, u64::MAX, 0);
    assert_eq!(decision.verify_row_count, 8);
    assert!(decision.expected_tokens_per_ms > 1.0 / 14.0);
}

#[test]
fn should_fall_back_to_plain_decode_when_confidence_is_too_low_to_pay() {
    let mut policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeStreamed, 8);
    policy.seed_baseline_step_ms(20.0);
    let low_confidences = [0.10f32; 7];
    let decision = policy.select_chain_verify_rows(&[1, 4, 6, 8], &low_confidences, u64::MAX, 0);
    assert_eq!(decision.verify_row_count, 1);
    assert!((decision.expected_accepted_tokens - 1.0).abs() < 1e-9);
}

#[test]
fn should_cap_verify_width_from_memory_ledger_headroom() {
    let mut policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    policy.seed_baseline_step_ms(14.0);
    let high_confidences = [0.95f32; 7];
    let marginal_bytes_per_row = 128 * 1024 * 1024;
    // Headroom fits 3 extra rows -> max 4 rows total.
    let capped_four = policy.select_chain_verify_rows(
        &[1, 4, 6, 8],
        &high_confidences,
        3 * marginal_bytes_per_row,
        marginal_bytes_per_row,
    );
    assert_eq!(capped_four.verify_row_count, 4);

    // Zero headroom forces plain decode (`T* = 1`).
    let zero_headroom = policy.select_chain_verify_rows(
        &[1, 4, 6, 8],
        &high_confidences,
        0,
        marginal_bytes_per_row,
    );
    assert_eq!(zero_headroom.verify_row_count, 1);

    // Between-bucket headroom (e.g. 2 extra rows -> cap 3 on &[1, 4, 6, 8]) evaluates
    // the effective cap directly instead of dropping straight to 1.
    let between_buckets = policy.select_chain_verify_rows(
        &[1, 4, 6, 8],
        &high_confidences,
        2 * marginal_bytes_per_row,
        marginal_bytes_per_row,
    );
    assert_eq!(between_buckets.verify_row_count, 3);
}

#[test]
fn should_sanitize_nan_and_out_of_range_confidences_and_invalid_latencies() {
    let mut policy = DraftPolicy::new(DraftTargetCostProfile::Dense, 16);
    policy.seed_baseline_step_ms(f64::NAN);
    policy.seed_baseline_step_ms(-5.0);
    assert!(!policy.has_baseline_seed());

    policy.seed_baseline_step_ms(10.0);
    policy.observe_latency(0, 10.0);
    policy.observe_latency(99, 10.0);
    policy.observe_latency(4, f64::INFINITY);
    policy.observe_latency(4, 0.0);
    assert_eq!(policy.baseline_step_ms(), Some(10.0));

    assert_eq!(policy.calibrated_step_acceptance(f32::NAN), 0.0);
    assert_eq!(policy.calibrated_step_acceptance(f32::INFINITY), 0.0);
    let invalid_confidences = [f32::NAN, 0.99, 0.99];
    let expected = policy.expected_accepted_chain_tokens(&invalid_confidences, 4);
    assert!((expected - 1.0).abs() < 1e-9);
}

#[test]
fn should_calibrate_overconfident_bins_downward_and_fall_back() {
    let mut policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    policy.seed_baseline_step_ms(14.0);
    let overconfident = [0.95f32; 7];
    let initial_accept = policy.calibrated_step_acceptance(0.95);
    for _ in 0..40 {
        policy.observe_chain_outcomes(&overconfident, 0);
    }
    let calibrated_accept = policy.calibrated_step_acceptance(0.95);
    assert!(calibrated_accept < initial_accept * 0.4);
    let decision = policy.select_chain_verify_rows(&[1, 4, 6, 8], &overconfident, u64::MAX, 0);
    assert_eq!(decision.verify_row_count, 1);
}

#[test]
fn should_track_factored_latency_drift_and_relative_width_cost() {
    let mut policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    policy.seed_baseline_step_ms(10.0);
    let initial_eight_cost = policy.cost_ms(8);
    // Simulate heavy streamed cost at 8 rows (50 ms = 5x baseline).
    for _ in 0..30 {
        policy.observe_latency(8, 50.0);
        policy.observe_latency(1, 10.0);
    }
    assert!(policy.cost_ms(8) > initial_eight_cost * 1.8);
    assert!((policy.cost_ms(1) - 10.0).abs() < 1.5);
}

#[test]
fn should_evaluate_tree_expected_tokens_matching_chain_for_linear_parents() {
    let policy = DraftPolicy::new(DraftTargetCostProfile::Dense, 16);
    let step_confidences = [0.9f32, 0.8, 0.7, 0.6];
    let parents = [None, Some(0), Some(1), Some(2)];
    let mut reaches = Vec::new();
    let mut product = 1.0f32;
    for &step_confidence in &step_confidences {
        product *= step_confidence;
        reaches.push(product);
    }
    let chain_expected = policy.expected_accepted_chain_tokens(&step_confidences, 5);
    let tree_expected = policy.expected_accepted_tree_tokens(&parents, &reaches, 5);
    assert!((chain_expected - tree_expected).abs() < 1e-6);
}

#[test]
fn should_widen_and_narrow_dense_block_with_hysteresis() {
    let mut widener = DenseBlockWidener::new();
    assert_eq!(widener.current_block_rows(), DENSE_WIDE_BLOCK_ROWS);

    // One to three low wide rounds (< 3) do not thrash back to 8.
    widener.observe_round(2, 16);
    widener.observe_round(2, 16);
    widener.observe_round(2, 16);
    assert_eq!(widener.current_block_rows(), DENSE_WIDE_BLOCK_ROWS);

    // Medium/high round (>= 3) resets streak.
    widener.observe_round(3, 16);
    widener.observe_round(2, 16);
    widener.observe_round(1, 16);
    widener.observe_round(2, 16);
    assert_eq!(widener.current_block_rows(), DENSE_WIDE_BLOCK_ROWS);

    // Fourth consecutive low wide round (< 3) narrows to 8.
    widener.observe_round(2, 16);
    assert_eq!(widener.current_block_rows(), DENSE_COMPACT_BLOCK_ROWS);

    // Below widen threshold (< 4) stays compact; >= 4 widens back to 16.
    widener.observe_round(3, 8);
    assert_eq!(widener.current_block_rows(), DENSE_COMPACT_BLOCK_ROWS);
    widener.observe_round(4, 8);
    assert_eq!(widener.current_block_rows(), DENSE_WIDE_BLOCK_ROWS);
}

#[test]
fn should_arbitrate_context_copy_using_calibrated_match_buckets_and_margin() {
    let mut policy = DraftPolicy::new(DraftTargetCostProfile::Dense, 16);
    policy.seed_baseline_step_ms(20.0);
    // High neural rate (0.30 tok/ms = 6 tokens / 20 ms).
    let neural_rate = 0.30;

    // Short match (<6) has low acceptance prior -> should not preempt neural drafter.
    assert!(!policy.should_prefer_context_copy(4, 4, neural_rate));

    // Long match (>=24) proposing 12 tokens has ~0.90^j expected > 7 tokens -> beats 1.03x margin.
    assert!(policy.should_prefer_context_copy(32, 12, neural_rate));

    // Zero tokens or negative/NaN neural rate must return false.
    assert!(!policy.should_prefer_context_copy(32, 0, neural_rate));
    assert!(!policy.should_prefer_context_copy(32, 12, f64::NAN));

    // If long copies repeatedly fail, calibrated bucket drops and stops preempting.
    for _ in 0..30 {
        policy.observe_context_copy(32, 8, 0);
    }
    assert!(policy.context_copy_bucket_acceptance(32) < 0.25);
    assert!(!policy.should_prefer_context_copy(32, 12, neural_rate));
}
