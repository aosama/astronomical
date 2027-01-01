use engine_core::speculative_decoding::draft_policy::{
    DENSE_COMPACT_BLOCK_ROWS, DENSE_WIDE_BLOCK_ROWS, DenseBlockWidener, DraftPolicy,
    DraftTargetCostProfile,
};

fn cumulative_reaches(step_confidences: &[f32]) -> Vec<f32> {
    let mut cumulative = 1.0f32;
    step_confidences
        .iter()
        .map(|&confidence| {
            cumulative *= confidence;
            cumulative
        })
        .collect()
}

#[test]
fn should_select_verify_rows_with_headroom_caps_calibration_and_sanitization() {
    let mut resident = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    resident.seed_baseline_step_ms(14.0);
    let high_conf = [0.95f32; 7];
    let wide = resident.select_chain_verify_rows(&[1, 4, 6, 8], &high_conf, u64::MAX, 0);
    assert_eq!(wide.verify_row_count, 8);
    assert!(wide.expected_tokens_per_ms > 1.0 / 14.0);

    let row_bytes = 128 * 1024 * 1024;
    for (headroom_rows, expected_rows) in [(3, 4), (2, 3), (0, 1)] {
        let capped = resident.select_chain_verify_rows(
            &[1, 4, 6, 8],
            &high_conf,
            headroom_rows * row_bytes,
            row_bytes,
        );
        assert_eq!(capped.verify_row_count, expected_rows);
    }
    assert_eq!(
        resident.headroom_capped_max_rows(u64::MAX, 12 * 1024 * 1024),
        8
    );
    assert_eq!(
        resident.headroom_capped_copy_rows(u64::MAX, 12 * 1024 * 1024),
        16
    );
    assert_eq!(resident.headroom_capped_copy_rows(u64::MAX, 0), 16);
    assert_eq!(
        resident.headroom_capped_copy_rows(5 * 12 * 1024 * 1024, 12 * 1024 * 1024),
        6
    );
    assert_eq!(resident.headroom_capped_copy_rows(0, 12 * 1024 * 1024), 1);

    let initial_accept = resident.calibrated_step_acceptance(0.95);
    for _ in 0..40 {
        resident.observe_chain_outcomes(&high_conf, 0);
    }
    assert!(resident.calibrated_step_acceptance(0.95) < initial_accept * 0.4);
    assert_eq!(
        resident
            .select_chain_verify_rows(&[1, 4, 6, 8], &high_conf, u64::MAX, 0)
            .verify_row_count,
        1
    );

    let mut dense = DraftPolicy::new(DraftTargetCostProfile::Dense, 16);
    dense.seed_baseline_step_ms(f64::NAN);
    dense.seed_baseline_step_ms(-5.0);
    assert!(!dense.has_baseline_seed());
    dense.seed_baseline_step_ms(10.0);
    for (bad_rows, bad_ms) in [(0, 10.0), (99, 10.0), (4, f64::INFINITY), (4, 0.0)] {
        dense.observe_latency(bad_rows, bad_ms);
    }
    assert_eq!(dense.baseline_step_ms(), Some(10.0));
    assert_eq!(dense.calibrated_step_acceptance(f32::NAN), 0.0);
    assert!((dense.expected_accepted_chain_tokens(&[f32::NAN, 0.99], 3) - 1.0).abs() < 1e-9);

    let linear_steps = [0.9f32, 0.8, 0.7, 0.6];
    let linear_reaches = cumulative_reaches(&linear_steps);
    let chain_tokens = dense.expected_accepted_chain_tokens(&linear_steps, 5);
    let tree_tokens =
        dense.expected_accepted_tree_tokens(&[None, Some(0), Some(1), Some(2)], &linear_reaches, 5);
    assert!((chain_tokens - tree_tokens).abs() < 1e-6);
}

#[test]
fn should_track_factored_latency_preserve_unobserved_ratios_winsorize_spikes_and_keep_monotonicity()
{
    let mut drift_policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    drift_policy.seed_baseline_step_ms(10.0);
    let initial_eight = drift_policy.cost_ms(8);
    for _ in 0..30 {
        drift_policy.observe_latency(8, 50.0);
        drift_policy.observe_latency(1, 10.0);
    }
    assert!(drift_policy.cost_ms(8) > initial_eight * 1.8);
    assert!((drift_policy.cost_ms(1) - 10.0).abs() < 1.5);

    let mut ratio_policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    ratio_policy.seed_baseline_step_ms(18.0);
    let prior_ratio = ratio_policy.cost_ms(8) / ratio_policy.cost_ms(6);
    for _ in 0..25 {
        ratio_policy.observe_latency(6, 27.5);
    }
    assert!(((ratio_policy.cost_ms(8) / ratio_policy.cost_ms(6)) - prior_ratio).abs() < 1e-6);
    assert_eq!(
        ratio_policy
            .select_chain_verify_rows(&[1, 4, 6, 8], &[0.92f32; 7], u64::MAX, 0)
            .verify_row_count,
        8
    );
    for _ in 0..40 {
        ratio_policy.observe_latency(8, 48.0);
    }
    let anchored_eight = ratio_policy.cost_ms(8);
    ratio_policy.observe_latency(6, 27.5);
    assert!((ratio_policy.cost_ms(8) - anchored_eight).abs() < 1.0);

    let mut spike_policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    spike_policy.seed_baseline_step_ms(14.2);
    let baseline_eight = spike_policy.cost_ms(8);
    spike_policy.observe_latency(8, 150.0);
    assert!(spike_policy.cost_ms(8) < baseline_eight * 1.15);
    for _ in 0..10 {
        spike_policy.observe_latency(4, 22.6);
    }
    for _ in 0..5 {
        spike_policy.observe_latency(1, 18.0);
    }
    for _ in 0..15 {
        spike_policy.observe_latency(6, 27.5);
    }
    assert!(spike_policy.cost_ms(4) <= spike_policy.cost_ms(6));
    assert!(spike_policy.cost_ms(6) <= spike_policy.cost_ms(8));

    let mut streamed = DraftPolicy::new(DraftTargetCostProfile::SparseMoeStreamed, 8);
    streamed.seed_baseline_step_ms(28.0);
    let streamed_eight = streamed.cost_ms(8);
    streamed.update_profile_if_changed(DraftTargetCostProfile::SparseMoeResident);
    assert!(!streamed.has_baseline_seed());
    assert!(streamed.cost_ms(8) < streamed_eight);
}

fn tree_rows_after_draft(
    policy: &DraftPolicy,
    reaches: &[f32],
    headroom_bytes: u64,
    sunk_draft_ms: f64,
) -> engine_core::speculative_decoding::draft_policy::DraftWidthDecision {
    let parents = [None, Some(0), Some(1), Some(2), Some(3), Some(4), Some(5)];
    let marginal_bytes = if headroom_bytes == u64::MAX {
        0
    } else {
        64 * 1024 * 1024
    };
    policy.select_tree_verify_rows_after_draft(
        &[1, 2, 4, 6, 8],
        &parents,
        reaches,
        headroom_bytes,
        marginal_bytes,
        sunk_draft_ms,
    )
}

#[test]
fn should_price_sunk_draft_cost_without_starving_trees_and_widen_dense_blocks_with_hysteresis() {
    let mut streamed = DraftPolicy::new(DraftTargetCostProfile::SparseMoeStreamed, 8);
    streamed.seed_baseline_step_ms(20.0);
    assert_eq!(
        streamed
            .select_chain_verify_rows(&[1, 4, 6, 8], &[0.10f32; 7], u64::MAX, 0)
            .verify_row_count,
        1
    );

    let mut policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    policy.seed_baseline_step_ms(16.0);
    let moderate_reaches = cumulative_reaches(&[0.45f32, 0.30, 0.25, 0.20, 0.15, 0.10, 0.10]);
    assert!(tree_rows_after_draft(&policy, &moderate_reaches, u64::MAX, 3.5).verify_row_count >= 2);

    for _ in 0..10 {
        policy.observe_latency(4, 23.0);
        policy.observe_latency(2, 21.5);
    }
    assert!(policy.cost_ms(4) < 25.0);
    let healthy_reaches = cumulative_reaches(&[0.65f32, 0.55, 0.45, 0.20, 0.15, 0.10, 0.10]);
    assert!(tree_rows_after_draft(&policy, &healthy_reaches, u64::MAX, 3.2).verify_row_count >= 4);
    assert_eq!(
        tree_rows_after_draft(&policy, &moderate_reaches, 0, 3.5).verify_row_count,
        1
    );
    assert!(
        tree_rows_after_draft(&policy, &moderate_reaches, u64::MAX, f64::NAN)
            .expected_cost_ms
            .is_finite()
    );
    policy.observe_latency(1, 500.0);
    assert!(policy.cost_ms(1) < 18.0);

    let mut widener = DenseBlockWidener::new();
    for accepted_count in [2, 2, 2, 3, 2, 1, 2] {
        widener.observe_round(accepted_count, 16);
        assert_eq!(widener.current_block_rows(), DENSE_WIDE_BLOCK_ROWS);
    }
    widener.observe_round(2, 16);
    assert_eq!(widener.current_block_rows(), DENSE_COMPACT_BLOCK_ROWS);
    widener.observe_round(3, 8);
    assert_eq!(widener.current_block_rows(), DENSE_COMPACT_BLOCK_ROWS);
    widener.observe_round(4, 8);
    assert_eq!(widener.current_block_rows(), DENSE_WIDE_BLOCK_ROWS);
}

#[test]
fn should_arbitrate_and_price_context_copy_excluding_skipped_drafter_latency() {
    let mut dense = DraftPolicy::new(DraftTargetCostProfile::Dense, 16);
    dense.seed_baseline_step_ms(20.0);
    assert!(!dense.should_prefer_context_copy(4, 4, 0.30));
    assert!(dense.should_prefer_context_copy(32, 12, 0.30));
    assert!(!dense.should_prefer_context_copy(32, 0, 0.30));
    assert!(!dense.should_prefer_context_copy(32, 12, f64::NAN));
    for _ in 0..30 {
        dense.observe_context_copy(32, 8, 0);
    }
    assert!(dense.context_copy_bucket_acceptance(32) < 0.25);
    assert!(!dense.should_prefer_context_copy(32, 12, 0.30));

    let mut resident = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    resident.seed_baseline_step_ms(14.5);
    for _ in 0..10 {
        resident.observe_neural_draft_latency(4.5);
        resident.observe_latency(8, 34.0);
    }
    let neural_rate = 6.84 / 34.0;
    assert!(resident.context_copy_cost_ms(8) < resident.cost_ms(8) - 3.0);
    assert!(resident.should_prefer_context_copy(24, 7, neural_rate));
    assert!(resident.should_prefer_context_copy(24, 15, neural_rate));

    let neural_eight = resident.cost_ms(8);
    resident.observe_context_copy_latency(16, 44.0);
    resident.observe_context_copy_latency(16, 250.0);
    assert!(resident.context_copy_cost_ms(16) < 50.0);
    assert!((resident.cost_ms(8) - neural_eight).abs() < 1e-6);

    resident.observe_neural_draft_latency(f64::NAN);
    resident.observe_neural_draft_latency(-5.0);
    for (bad_rows, bad_ms) in [(1, 5.0), (99, 5.0), (16, f64::INFINITY)] {
        resident.observe_context_copy_latency(bad_rows, bad_ms);
    }
    assert!(resident.context_copy_cost_ms(16).is_finite());

    resident.update_profile_if_changed(DraftTargetCostProfile::SparseMoeStreamed);
    assert_eq!(resident.context_copy_cost_ms(8), resident.cost_ms(8));
}

#[test]
fn should_recover_from_transient_stall_poisoning_during_plain_decode_streak() {
    // Reproduce #3697: a temporary stall pushes relative costs b(2..=8) far
    // above their real ratios, then fast T=1 recovery would stay trapped at
    // T=1 forever if stale widths never relaxed back toward their prior.
    let mut policy = DraftPolicy::new(DraftTargetCostProfile::SparseMoeResident, 8);
    policy.seed_baseline_step_ms(18.0);
    for _ in 0..80 {
        policy.observe_latency(8, 300.0);
        policy.observe_latency(4, 220.0);
        policy.observe_latency(2, 160.0);
    }
    let poisoned_eight = policy.cost_ms(8);
    // Negative / pre-recovery check: right after stall recovery on a single
    // fast T=1 sample, poisoned b(8) still forces T=1 even on confident drafts.
    policy.observe_latency(1, 18.0);
    let healthy_reaches = cumulative_reaches(&[0.72f32, 0.65, 0.55, 0.45, 0.35, 0.25, 0.20]);
    assert!(poisoned_eight > 50.0);
    let mut recovered_width = 1;
    for _ in 0..80 {
        policy.observe_latency(1, 18.0);
        let decision = tree_rows_after_draft(&policy, &healthy_reaches, u64::MAX, 3.0);
        if decision.verify_row_count > 1 {
            recovered_width = decision.verify_row_count;
            break;
        }
    }
    assert!(
        recovered_width >= 4,
        "plain-decode streak must heal poisoned relative costs and re-admit speculative widths (got T={recovered_width})"
    );
    assert!(policy.cost_ms(8) < poisoned_eight);
}
