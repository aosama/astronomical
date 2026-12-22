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

#[test]
fn should_preserve_relative_ratio_to_unobserved_wider_widths_preventing_starvation() {
    let mut policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    // Warmup seeded T=1 slightly slow (`18.0 ms`), while actual T=6 runs in `27.5 ms`.
    policy.seed_baseline_step_ms(18.0);
    let initial_ratio = policy.cost_ms(8) / policy.cost_ms(6);
    for _ in 0..25 {
        policy.observe_latency(6, 27.5);
    }
    let ratio_after_six_observations = policy.cost_ms(8) / policy.cost_ms(6);
    assert!(
        (ratio_after_six_observations - initial_ratio).abs() < 1e-6,
        "unobserved T=8 must keep its prior ratio to T=6 instead of forming a starvation cliff: before={initial_ratio}, after={ratio_after_six_observations}"
    );

    // High-confidence 7-step chain must still select T=8 rather than getting stuck at T=6.
    let high_confidences = [0.92f32; 7];
    let decision = policy.select_chain_verify_rows(&[1, 4, 6, 8], &high_confidences, u64::MAX, 0);
    assert_eq!(decision.verify_row_count, 8);

    // Once T=8 itself is observed as truly expensive, T=8 tracks its own measured
    // cost independently and stays expensive after one T=6 observation.
    for _ in 0..40 {
        policy.observe_latency(8, 48.0);
    }
    let observed_eight_cost = policy.cost_ms(8);
    assert!(observed_eight_cost > 35.0);
    policy.observe_latency(6, 27.5);
    let eight_cost_after_six = policy.cost_ms(8);
    assert!(
        (eight_cost_after_six - observed_eight_cost).abs() < 1.0,
        "already-observed T=8 must remain anchored to its own latency instead of collapsing on one T=6 observation"
    );
}

#[test]
fn should_resist_single_cold_compile_spike_and_reset_curve_on_profile_change() {
    let mut policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    policy.seed_baseline_step_ms(14.5);
    let initial_eight_cost = policy.cost_ms(8);
    // Simulate a single 150 ms Metal shader compilation spike on T=8.
    policy.observe_latency(8, 150.0);
    assert!(
        policy.cost_ms(8) < initial_eight_cost * 1.15,
        "a single cold compile spike must be winsorized instead of poisoning T=8"
    );
    let high_confidences = [0.92f32; 7];
    let decision = policy.select_chain_verify_rows(&[1, 4, 6, 8], &high_confidences, u64::MAX, 0);
    assert_eq!(decision.verify_row_count, 8);

    // Switching from streamed to resident resets both the relative curve and
    // the stale streamed T=1 baseline so streamed latency never crushes
    // resident b(T).
    let mut streamed_policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeStreamed, 8);
    streamed_policy.seed_baseline_step_ms(28.0);
    let streamed_eight_cost = streamed_policy.cost_ms(8);
    streamed_policy.update_profile_if_changed(DraftTargetCostProfile::SparseMoeResident);
    assert!(!streamed_policy.has_baseline_seed());
    assert!(!streamed_policy.has_direct_plain_baseline());
    assert!(streamed_policy.cost_ms(8) < streamed_eight_cost);
}

#[test]
fn should_keep_relative_width_costs_non_decreasing_under_inflated_baseline() {
    let mut policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    policy.seed_baseline_step_ms(14.2);
    // Anchor T=4 at its real latency (~22.6 ms -> b(4) ~ 1.59).
    for _ in 0..10 {
        policy.observe_latency(4, 22.6);
    }
    // Simulate a noisy slow T=1 step pulling `global_scale_ms` up, followed by
    // fast T=6 observations. Monotonicity must keep `cost(4) <= cost(6) <= cost(8)`.
    for _ in 0..5 {
        policy.observe_latency(1, 18.0);
    }
    for _ in 0..15 {
        policy.observe_latency(6, 27.5);
    }
    assert!(
        policy.cost_ms(4) <= policy.cost_ms(6),
        "T=6 must never appear cheaper than T=4: cost(4)={}, cost(6)={}",
        policy.cost_ms(4),
        policy.cost_ms(6)
    );
    assert!(
        policy.cost_ms(6) <= policy.cost_ms(8),
        "T=8 must never appear cheaper than T=6: cost(6)={}, cost(8)={}",
        policy.cost_ms(6),
        policy.cost_ms(8)
    );
}

#[test]
fn should_account_for_sunk_draft_cost_and_winsorize_direct_plain_spikes() {
    let mut policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    policy.seed_baseline_step_ms(16.0);

    // Moderate prose confidence (0.45): T=2 (b(2)=1.38) beats post-draft plain
    // decode cleanly, whereas without T=2 or sunk-draft pricing it would drop to T=1.
    let moderate_prose = [0.45f32, 0.30, 0.25, 0.20, 0.15, 0.10, 0.10];
    let parents = [None, Some(0), Some(1), Some(2), Some(3), Some(4), Some(5)];
    let mut reaches = Vec::new();
    let mut cumulative = 1.0f32;
    for &step_confidence in &moderate_prose {
        cumulative *= step_confidence;
        reaches.push(cumulative);
    }
    let with_sunk_draft = policy.select_tree_verify_rows_after_draft(
        &[1, 2, 4, 6, 8],
        &parents,
        &reaches,
        u64::MAX,
        0,
        3.5,
    );
    assert!(
        with_sunk_draft.verify_row_count >= 2,
        "moderate prose after a 3.5 ms drafter pass must keep >= 2 verify rows, got {}",
        with_sunk_draft.verify_row_count
    );

    // Observing T=2 at realistic resident latency (~21.5 ms on 16.0 ms plain)
    // must NOT inflate b(4) and starve T=4 on healthy multi-token prose trees.
    for _ in 0..10 {
        policy.observe_latency(4, 23.0);
    }
    for _ in 0..10 {
        policy.observe_latency(2, 21.5);
    }
    assert!(
        policy.cost_ms(4) < 25.0,
        "observing T=2 at 21.5 ms must not inflate T=4 past 25 ms, got {} ms",
        policy.cost_ms(4)
    );
    let healthy_prose = [0.65f32, 0.55, 0.45, 0.20, 0.15, 0.10, 0.10];
    let mut healthy_reaches = Vec::new();
    let mut healthy_cum = 1.0f32;
    for &step_confidence in &healthy_prose {
        healthy_cum *= step_confidence;
        healthy_reaches.push(healthy_cum);
    }
    let decision_healthy = policy.select_tree_verify_rows_after_draft(
        &[1, 2, 4, 6, 8],
        &parents,
        &healthy_reaches,
        u64::MAX,
        0,
        3.2,
    );
    assert!(
        decision_healthy.verify_row_count >= 4,
        "healthy prose must retain >= 4 verify rows after T=2 observations, got {}",
        decision_healthy.verify_row_count
    );

    // Edge/negative: zero headroom still forces T=1 even with sunk draft cost,
    // and non-finite / negative sunk_draft_ms are sanitized cleanly.
    let zero_headroom = policy.select_tree_verify_rows_after_draft(
        &[1, 2, 4, 6, 8],
        &parents,
        &reaches,
        0,
        64 * 1024 * 1024,
        3.5,
    );
    assert_eq!(zero_headroom.verify_row_count, 1);
    let sanitized = policy.select_tree_verify_rows_after_draft(
        &[1, 2, 4, 6, 8],
        &parents,
        &reaches,
        u64::MAX,
        0,
        f64::NAN,
    );
    assert!(sanitized.expected_cost_ms.is_finite());

    // A single 500 ms OS preemption spike on T=1 must be winsorized instead of
    // inflating `global_scale_ms` by 5x.
    policy.observe_latency(1, 500.0);
    assert!(
        policy.cost_ms(1) < 18.0,
        "direct T=1 upward stall must be winsorized, got {} ms",
        policy.cost_ms(1)
    );
}

#[test]
fn should_price_context_copy_without_skipped_drafter_latency_and_learn_verify_cost() {
    let mut policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    policy.seed_baseline_step_ms(14.5);
    // Simulate resident DFlash2 round taking 34.0 ms total with 4.5 ms drafter step,
    // yielding 6.84 tokens/round (0.201 tok/ms).
    for _ in 0..10 {
        policy.observe_neural_draft_latency(4.5);
        policy.observe_latency(8, 34.0);
    }
    let neural_rate = 6.84 / 34.0;
    assert!(
        policy.context_copy_cost_ms(8) < policy.cost_ms(8) - 3.0,
        "context_copy cost must exclude skipped drafter latency: copy={}, full={}",
        policy.context_copy_cost_ms(8),
        policy.cost_ms(8)
    );
    assert!(
        policy.should_prefer_context_copy(24, 7, neural_rate),
        "verified >=24 copy skipping DFlash2 drafter should beat 0.201 tok/ms neural rate"
    );
    assert!(
        policy.should_prefer_context_copy(24, 15, neural_rate),
        "wide 15-token copy skipping DFlash2 drafter should beat 0.201 tok/ms neural rate"
    );

    // Direct verify-only observations at T=16 refine copy cost independently without
    // polluting neural latency, and a single compile spike is winsorized.
    let neural_eight_before = policy.cost_ms(8);
    policy.observe_context_copy_latency(16, 44.0);
    policy.observe_context_copy_latency(16, 250.0);
    assert!(
        policy.context_copy_cost_ms(16) < 50.0,
        "single cold compile spike at T=16 must be winsorized: got {}",
        policy.context_copy_cost_ms(16)
    );
    assert!((policy.cost_ms(8) - neural_eight_before).abs() < 1e-6);

    // Negative/invalid observations must be ignored safely.
    policy.observe_neural_draft_latency(f64::NAN);
    policy.observe_neural_draft_latency(-5.0);
    policy.observe_context_copy_latency(1, 5.0);
    policy.observe_context_copy_latency(99, 5.0);
    policy.observe_context_copy_latency(16, f64::INFINITY);
    assert!(policy.context_copy_cost_ms(16).is_finite());

    // Profile change clears stale copy/drafter latency observations.
    policy.update_profile_if_changed(DraftTargetCostProfile::SparseMoeStreamed);
    assert_eq!(policy.context_copy_cost_ms(8), policy.cost_ms(8));
}

#[test]
fn should_cap_context_copy_rows_by_headroom_independently_of_neural_node_budget() {
    let policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    // Neural DFlash2 stays capped at max_verify_rows (8), while context_copy can
    // reach MAXIMUM_POLICY_VERIFY_ROWS (16) when memory headroom allows.
    assert_eq!(
        policy.headroom_capped_max_rows(u64::MAX, 12 * 1024 * 1024),
        8
    );
    assert_eq!(
        policy.headroom_capped_copy_rows(u64::MAX, 12 * 1024 * 1024),
        16
    );
    assert_eq!(policy.headroom_capped_copy_rows(u64::MAX, 0), 16);

    // Tight headroom still constrains context_copy strictly below active limit.
    let tight_headroom_bytes = 5 * 12 * 1024 * 1024;
    assert_eq!(
        policy.headroom_capped_copy_rows(tight_headroom_bytes, 12 * 1024 * 1024),
        6
    );
    assert_eq!(policy.headroom_capped_copy_rows(0, 12 * 1024 * 1024), 1);
}
