//! Unit tests for [`AneSpeculationPayoff`]: positive speculative retention,
//! negative low-acceptance exponential backoff, and warmup boundary conditions.

use super::*;

#[test]
fn should_stay_active_when_acceptance_beats_break_even_and_backoff_exponentially_when_below() {
    let mut payoff = AneSpeculationPayoff::new();
    assert!(!payoff.is_cooling_down());
    assert!(payoff.should_record_plain_step_taps());

    // Positive: strong acceptance (3+ kept/round) never triggers cooldown.
    for _ in 0..8 {
        payoff.record_speculative_round(2, 36.0);
        assert!(!payoff.is_cooling_down());
    }

    // Negative: rolling 4-round average drops below DEFAULT_BREAK_EVEN_KEPT (1.75)
    // once [3, 1, 1, 1] -> avg 1.50, triggering initial 24-token cooldown.
    payoff.record_speculative_round(0, 38.0);
    assert!(!payoff.is_cooling_down());
    payoff.record_speculative_round(0, 38.0);
    assert!(!payoff.is_cooling_down());
    payoff.record_speculative_round(0, 38.0);
    assert!(payoff.is_cooling_down());
    assert_eq!(payoff.cooldown_remaining, INITIAL_COOLDOWN_TOKENS);
    // Edge: during early cooldown, skip plain tap capture; enable during last 8 tokens.
    assert!(!payoff.should_record_plain_step_taps());
    for _ in 0..(INITIAL_COOLDOWN_TOKENS - COOLDOWN_TAP_WARMUP_TOKENS) {
        payoff.record_plain_token(22.0);
    }
    assert!(payoff.should_record_plain_step_taps());
    for _ in 0..COOLDOWN_TAP_WARMUP_TOKENS {
        payoff.record_plain_token(22.0);
    }
    assert!(!payoff.is_cooling_down());

    // Measured ratio (38 / 22 = 1.727) catches 1.25 kept/round over 4-round window
    // and doubles cooldown to 48 tokens.
    for accepted in [1, 0, 0, 0] {
        payoff.record_speculative_round(accepted, 38.0);
    }
    assert!(payoff.is_cooling_down());
    assert_eq!(payoff.cooldown_remaining, INITIAL_COOLDOWN_TOKENS * 2);

    // Boundary: recovering with >= 2 accepted tokens resets backoff to 24.
    while payoff.is_cooling_down() {
        payoff.record_plain_token(22.0);
    }
    payoff.record_speculative_round(2, 36.0);
    assert_eq!(payoff.next_cooldown_tokens, INITIAL_COOLDOWN_TOKENS);
}

#[test]
fn should_ignore_non_finite_or_zero_timing_samples_and_clamp_break_even_ratio() {
    let mut payoff = AneSpeculationPayoff::new();
    payoff.record_speculative_round(1, f64::NAN);
    payoff.record_plain_token(0.0);
    assert!((payoff.break_even_kept_per_round() - DEFAULT_BREAK_EVEN_KEPT).abs() < 1e-6);

    // Extreme low ratio clamps to MIN_BREAK_EVEN_KEPT.
    payoff.record_speculative_round(2, 5.0);
    payoff.record_plain_token(50.0);
    assert!((payoff.break_even_kept_per_round() - MIN_BREAK_EVEN_KEPT).abs() < 1e-6);

    // Extreme high ratio clamps to MAX_BREAK_EVEN_KEPT.
    let mut high = AneSpeculationPayoff::new();
    high.record_speculative_round(2, 500.0);
    high.record_plain_token(10.0);
    assert!((high.break_even_kept_per_round() - MAX_BREAK_EVEN_KEPT).abs() < 1e-6);
}
