use super::AdaptiveMtpDepthController;

#[test]
fn should_keep_configured_depth_and_never_park_when_fixed() {
    let mut controller = AdaptiveMtpDepthController::fixed(3);
    controller.observe_ordinary_step(10.0);
    for _ in 0..32 {
        controller.observe_mtp_round(3, 0, 40.0);
    }
    assert_eq!(controller.current_depth(), 3);
    assert!(!controller.should_park());
    assert!(!controller.is_parked());
}

#[test]
fn should_select_deeper_draft_when_acceptance_is_high() {
    let mut controller = AdaptiveMtpDepthController::adaptive(2, 4);
    controller.observe_ordinary_step(15.0);
    // Simulate calibration across depths where high acceptance makes d=4 win:
    // d=1 -> 1.9 / 21ms = 0.090 tok/ms
    // d=2 -> 2.7 / 23ms = 0.117 tok/ms
    // d=3 -> 3.4 / 25ms = 0.136 tok/ms
    // d=4 -> 4.1 / 27ms = 0.152 tok/ms
    for _ in 0..40 {
        let depth = controller.current_depth();
        let round_ms = 19.0 + (depth as f64) * 2.0;
        controller.observe_mtp_round(depth, depth, round_ms);
    }
    assert_eq!(controller.current_depth(), 4);
    assert!(!controller.should_park());
    assert!(controller.score(4) > controller.score(2));
}

#[test]
fn should_park_quickly_on_clear_loss_and_recover_after_cooldown() {
    let mut controller = AdaptiveMtpDepthController::adaptive(1, 2);
    controller.observe_ordinary_step(10.0); // 0.100 tok/ms
    // Calibrate d=1 and d=2 with 0% acceptance and slow 25ms rounds -> 0.04 tok/ms (< 0.9 * 0.10)
    for _ in 0..20 {
        if controller.should_park() {
            break;
        }
        let depth = controller.current_depth();
        controller.observe_mtp_round(depth, 0, 25.0);
    }
    assert!(controller.should_park());
    controller.park();
    assert!(controller.is_parked());
    for _ in 0..127 {
        controller.observe_ordinary_step(10.0);
        assert!(controller.is_parked());
    }
    controller.observe_ordinary_step(10.0);
    assert!(!controller.is_parked());
}

#[test]
fn should_ignore_out_of_range_depth_observations() {
    let mut controller = AdaptiveMtpDepthController::adaptive(2, 3);
    controller.observe_mtp_round(0, 0, 20.0);
    controller.observe_mtp_round(99, 5, 20.0);
    assert_eq!(controller.current_depth(), 2);
    assert_eq!(controller.score(0), 0.0);
    assert_eq!(controller.score(99), 0.0);
}

#[test]
fn should_park_on_marginal_loss_streak_and_double_cooldown_exponentially() {
    let mut controller = AdaptiveMtpDepthController::adaptive(1, 1);
    controller.observe_ordinary_step(10.0); // 0.100 tok/ms
    // 1.0 / 11.2 = 0.0893 tok/ms: stays above clear-loss (0.085) so only the
    // 16-round marginal-loss streak can trigger parking.
    for round_index in 0..24 {
        controller.observe_mtp_round(1, 0, 11.2);
        if round_index < 12 {
            assert!(!controller.should_park());
        }
        if controller.should_park() {
            break;
        }
    }
    assert!(controller.should_park());
    controller.park();
    // First cooldown is 128 ordinary steps; second park doubles it to 256.
    for _ in 0..128 {
        controller.observe_ordinary_step(10.0);
    }
    assert!(!controller.is_parked());
    controller.park();
    for _ in 0..255 {
        controller.observe_ordinary_step(10.0);
        assert!(controller.is_parked());
    }
    controller.observe_ordinary_step(10.0);
    assert!(!controller.is_parked());
}

#[test]
fn should_clamp_zero_or_inverted_depth_bounds() {
    let fixed_zero = AdaptiveMtpDepthController::fixed(0);
    assert_eq!(fixed_zero.current_depth(), 1);
    let inverted = AdaptiveMtpDepthController::adaptive(5, 2);
    assert_eq!(inverted.current_depth(), 2);
}

#[test]
fn should_reprobe_stale_deeper_depth_within_a_short_reply() {
    let mut controller = AdaptiveMtpDepthController::adaptive(2, 2);
    controller.observe_ordinary_step(15.0);
    // Calibration: position 0 accepts while position 1 rejects so p1 drops and
    // d=1 beats d=2 initially, while d=2 remains within CLOSE_RIVAL_FACTOR.
    for _ in 0..5 {
        controller.observe_mtp_round(2, 1, 22.0);
    }
    for _ in 0..5 {
        controller.observe_mtp_round(1, 1, 18.0);
    }
    assert_eq!(controller.current_depth(), 1);
    // Run ~3.5 seconds of d=1 rounds with high acceptance (simulating a reply
    // moving from prose into predictable code) and verify d=2 is re-probed
    // well inside a ~5-second 500-token reply (#3042).
    let mut saw_deeper_probe = false;
    for _ in 0..200 {
        let depth = controller.current_depth();
        if depth == 2 {
            saw_deeper_probe = true;
            break;
        }
        controller.observe_mtp_round(1, 1, 18.0);
    }
    assert!(
        saw_deeper_probe,
        "stale rival depth=2 should be re-probed within a short reply"
    );
}

#[test]
fn should_export_and_apply_latency_seed_skipping_cold_calibration_on_next_reply() {
    let fixed_controller = AdaptiveMtpDepthController::fixed(2);
    assert!(
        fixed_controller.export_latency_seed().is_none(),
        "fixed controllers should never export a latency seed"
    );

    let mut first_reply = AdaptiveMtpDepthController::adaptive(2, 3);
    first_reply.observe_ordinary_step(15.0);
    assert!(
        first_reply.export_latency_seed().is_none(),
        "uncalibrated controllers should not export a latency seed"
    );

    // Calibrate all 3 depths with d=1 clearly fastest on latency/acceptance.
    for _ in 0..25 {
        let depth = first_reply.current_depth();
        let (accepted, round_ms) = match depth {
            1 => (1, 14.0),
            2 => (1, 24.0),
            _ => (1, 36.0),
        };
        first_reply.observe_mtp_round(depth, accepted, round_ms);
    }
    assert_eq!(first_reply.current_depth(), 1);
    let latency_seed = first_reply
        .export_latency_seed()
        .expect("calibrated adaptive controller should export a latency seed");

    // Mismatched max_depth seed must be ignored.
    let mut mismatched_reply = AdaptiveMtpDepthController::adaptive(2, 2);
    mismatched_reply.apply_latency_seed(&latency_seed);
    assert_eq!(mismatched_reply.current_depth(), 2);

    // Matching max_depth reply starts at preferred depth=1 immediately and
    // skips cold calibration sweeps.
    let mut second_reply = AdaptiveMtpDepthController::adaptive(2, 3);
    second_reply.apply_latency_seed(&latency_seed);
    assert_eq!(second_reply.current_depth(), 1);
    assert!(second_reply.score(0) > 0.0);
    assert!(second_reply.score(1) > second_reply.score(3));
}

#[test]
fn should_refresh_ordinary_baseline_in_steady_state_after_calibration() {
    let fixed_controller = AdaptiveMtpDepthController::fixed(2);
    assert!(!fixed_controller.should_refresh_ordinary_baseline());

    let mut controller = AdaptiveMtpDepthController::adaptive(1, 2);
    // Slow post-prefill initial ordinary step (25ms -> score(0) = 0.040 tok/ms).
    controller.observe_ordinary_step(25.0);
    assert!(
        !controller.should_refresh_ordinary_baseline(),
        "should not refresh ordinary baseline before MTP depth calibration finishes"
    );

    // Calibrate d=1 and d=2 with 0% acceptance at 20ms (0.050 tok/ms), which
    // appears to beat the skewed 25ms post-prefill ordinary baseline.
    for _ in 0..6 {
        let depth = controller.current_depth();
        controller.observe_mtp_round(depth, 0, 20.0);
    }
    assert!(controller.should_refresh_ordinary_baseline());

    // Two steady-state ordinary steps at 10ms replace the skewed median with
    // 10ms (score(0) = 0.100 tok/ms), after which refresh stops.
    controller.observe_ordinary_step(10.0);
    assert!(controller.should_refresh_ordinary_baseline());
    controller.observe_ordinary_step(10.0);
    assert!(!controller.should_refresh_ordinary_baseline());
    assert!((controller.score(0) - 0.10).abs() < 1e-6);

    // Now that score(0) reflects steady-state decode, losing MTP rounds park.
    for _ in 0..4 {
        let depth = controller.current_depth();
        controller.observe_mtp_round(depth, 0, 20.0);
    }
    assert!(controller.should_park());
}
