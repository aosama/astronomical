//! Unit tests for [`AneSpeculationPayoff`]: positive speculative retention across
//! transient creative-prose dips, negative two-window and zero-streak exponential
//! backoff, and gap-free initial cooldown tap capture (issue #3551).

use super::*;

#[test]
fn should_tolerate_single_short_window_and_preserve_tap_continuity_across_first_cooldown() {
    let mut payoff = AneSpeculationPayoff::new();
    assert!(!payoff.is_cooling_down());
    assert!(payoff.should_record_plain_step_taps());

    // Positive: strong acceptance (3+ kept/round) never triggers cooldown.
    for _ in 0..DECISION_WINDOW_ROUNDS {
        payoff.record_speculative_round(2, 36.0);
        assert!(!payoff.is_cooling_down());
    }

    // Edge/boundary: ONE 16-round window below break-even (1 accepted every 4 rounds
    // -> avg 1.25 kept < 1.45, max zero streak 3 < 6) does NOT abort speculation yet.
    for round_index in 0..DECISION_WINDOW_ROUNDS {
        payoff.record_speculative_round(usize::from(round_index % 4 == 0), 38.0);
    }
    assert!(!payoff.is_cooling_down());

    // Negative: a SECOND consecutive short 16-round window enters the initial
    // 32-token cooldown, and EVERY token of that initial cooldown records taps
    // so re-probing preserves unbroken drafter KV continuity!
    for round_index in 0..DECISION_WINDOW_ROUNDS {
        payoff.record_speculative_round(usize::from(round_index % 4 == 0), 38.0);
    }
    assert!(payoff.is_cooling_down());
    assert_eq!(payoff.cooldown_remaining, INITIAL_COOLDOWN_TOKENS);
    for _ in 0..INITIAL_COOLDOWN_TOKENS {
        assert!(
            payoff.should_record_plain_step_taps(),
            "initial cooldown must capture all plain taps so drafter KV is never reset"
        );
        payoff.record_plain_token(22.0);
    }
    assert!(!payoff.is_cooling_down());

    // Re-probe after a cooldown backs off on a SINGLE short window (38/22 = 1.727 > 1.25)
    // and doubles cooldown to 64 tokens (skipping taps for first 32, capturing last 32).
    for round_index in 0..DECISION_WINDOW_ROUNDS {
        payoff.record_speculative_round(usize::from(round_index % 4 == 0), 38.0);
    }
    assert!(payoff.is_cooling_down());
    assert_eq!(payoff.cooldown_remaining, INITIAL_COOLDOWN_TOKENS * 2);
    assert!(!payoff.should_record_plain_step_taps());
    for _ in 0..(INITIAL_COOLDOWN_TOKENS * 2 - COOLDOWN_TAP_WARMUP_TOKENS) {
        payoff.record_plain_token(22.0);
    }
    assert!(payoff.should_record_plain_step_taps());
    while payoff.is_cooling_down() {
        payoff.record_plain_token(22.0);
    }

    // Boundary: zero-accept streak (6 rounds) triggers cooldown immediately, and
    // recovering with >= 2 accepted drafts resets backoff width to INITIAL_COOLDOWN_TOKENS.
    payoff.record_speculative_round(2, 36.0);
    assert_eq!(payoff.next_cooldown_tokens, INITIAL_COOLDOWN_TOKENS);
    for _ in 0..ZERO_ACCEPT_STREAK_LIMIT {
        payoff.record_speculative_round(0, 36.0);
    }
    assert!(payoff.is_cooling_down());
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

    // Explicit initial break-even clamps out-of-range and non-finite priors.
    let compact_prior = AneSpeculationPayoff::with_initial_break_even(1.52);
    assert!((compact_prior.break_even_kept_per_round() - 1.52).abs() < 1e-6);
    let nan_prior = AneSpeculationPayoff::with_initial_break_even(f64::NAN);
    assert!((nan_prior.break_even_kept_per_round() - DEFAULT_BREAK_EVEN_KEPT).abs() < 1e-6);
    let low_prior = AneSpeculationPayoff::with_initial_break_even(0.5);
    assert!((low_prior.break_even_kept_per_round() - MIN_BREAK_EVEN_KEPT).abs() < 1e-6);
    let high_prior = AneSpeculationPayoff::with_initial_break_even(9.0);
    assert!((high_prior.break_even_kept_per_round() - MAX_BREAK_EVEN_KEPT).abs() < 1e-6);
}
