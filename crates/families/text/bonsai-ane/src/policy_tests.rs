//! Unit tests for [`BonsaiAneExecutionPolicy`] geometry resolution and
//! per-tier `AneSpeculationPayoff` break-even gating.

use super::{
    BONSAI_ANE_MINIMUM_CONTEXT_COPY_MATCH_TOKENS, COMPACT_BONSAI_ANE_INITIAL_BREAK_EVEN_KEPT,
    COMPACT_BONSAI_ANE_MAX_HIDDEN_CHANNELS, LARGE_BONSAI_ANE_INITIAL_BREAK_EVEN_KEPT,
    resolve_bonsai_ane_execution_policy,
};
use crate::dflash_payoff::AneSpeculationPayoff;

#[test]
fn should_resolve_compact_4b_and_large_9b_pure_ane_execution_policies() {
    // Positive: Ternary-Bonsai-2-2B-ANE (H=2048) and Ternary-Bonsai-2-4B-ANE (H=2560).
    let compact_2b_policy = resolve_bonsai_ane_execution_policy(2_048);
    let compact_4b_policy = resolve_bonsai_ane_execution_policy(2_560);
    assert_eq!(compact_2b_policy, compact_4b_policy);
    assert!(
        (compact_4b_policy.initial_break_even_kept_per_round
            - COMPACT_BONSAI_ANE_INITIAL_BREAK_EVEN_KEPT)
            .abs()
            < 1e-9
    );
    assert!(compact_4b_policy.enable_zero_drafter_context_copy);
    assert_eq!(
        compact_4b_policy.minimum_context_copy_match_tokens,
        BONSAI_ANE_MINIMUM_CONTEXT_COPY_MATCH_TOKENS
    );

    // Positive: Ternary-Bonsai-2-9B-ANE (H=4096).
    let large_9b_policy = resolve_bonsai_ane_execution_policy(4_096);
    assert!(
        (large_9b_policy.initial_break_even_kept_per_round
            - LARGE_BONSAI_ANE_INITIAL_BREAK_EVEN_KEPT)
            .abs()
            < 1e-9
    );
    assert!(large_9b_policy.enable_zero_drafter_context_copy);
    assert_eq!(
        large_9b_policy.minimum_context_copy_match_tokens,
        BONSAI_ANE_MINIMUM_CONTEXT_COPY_MATCH_TOKENS
    );
    assert!(
        compact_4b_policy.initial_break_even_kept_per_round
            > large_9b_policy.initial_break_even_kept_per_round
    );
}

#[test]
fn should_switch_break_even_policy_at_exact_compact_hidden_channel_boundaries() {
    let degenerate_zero_policy = resolve_bonsai_ane_execution_policy(0);
    assert!(
        (degenerate_zero_policy.initial_break_even_kept_per_round
            - COMPACT_BONSAI_ANE_INITIAL_BREAK_EVEN_KEPT)
            .abs()
            < 1e-9
    );

    let at_compact_ceiling =
        resolve_bonsai_ane_execution_policy(COMPACT_BONSAI_ANE_MAX_HIDDEN_CHANNELS);
    assert!(
        (at_compact_ceiling.initial_break_even_kept_per_round
            - COMPACT_BONSAI_ANE_INITIAL_BREAK_EVEN_KEPT)
            .abs()
            < 1e-9
    );

    let above_compact_ceiling =
        resolve_bonsai_ane_execution_policy(COMPACT_BONSAI_ANE_MAX_HIDDEN_CHANNELS + 1);
    assert!(
        (above_compact_ceiling.initial_break_even_kept_per_round
            - LARGE_BONSAI_ANE_INITIAL_BREAK_EVEN_KEPT)
            .abs()
            < 1e-9
    );
}

#[test]
fn should_enter_cooldown_for_borderline_acceptance_on_compact_4b_while_retaining_on_9b() {
    let compact_policy = resolve_bonsai_ane_execution_policy(2_560);
    let large_policy = resolve_bonsai_ane_execution_policy(4_096);
    let mut compact_payoff = AneSpeculationPayoff::with_initial_break_even(
        compact_policy.initial_break_even_kept_per_round,
    );
    let mut large_payoff = AneSpeculationPayoff::with_initial_break_even(
        large_policy.initial_break_even_kept_per_round,
    );

    // Negative / tier differentiation: 7 rounds accepting 1 draft + 9 rounds
    // accepting 0 drafts (max zero streak <= 2) yields 23 / 16 = 1.4375 kept/round.
    // With 0.05 hysteresis (1.4875), 9B (break-even 1.45) keeps speculating,
    // whereas compact 4B (break-even 1.52) backs off to faster plain `reply_1`.
    let accepted_pattern = [1_usize, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0];
    for _window_index in 0..2 {
        for &accepted_count in &accepted_pattern {
            compact_payoff.record_speculative_round(accepted_count, 36.0);
            large_payoff.record_speculative_round(accepted_count, 114.0);
        }
    }
    assert!(compact_payoff.is_cooling_down());
    assert!(!large_payoff.is_cooling_down());
}
