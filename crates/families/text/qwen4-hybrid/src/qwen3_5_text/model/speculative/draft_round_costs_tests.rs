use std::time::Duration;

use super::{DraftRoundCosts, should_reset_for_expert_cache_capacity_change};

#[test]
fn should_have_no_break_even_until_both_costs_were_timed() {
    let costs = DraftRoundCosts::default();
    assert_eq!(costs.break_even_tokens_a_round(), None);
    costs.record_round(Duration::from_millis(38));
    assert_eq!(costs.break_even_tokens_a_round(), None);
    costs.record_plain_token(Duration::from_millis(19));
    assert_eq!(costs.break_even_tokens_a_round(), Some(2.0));
}

#[test]
fn should_have_no_break_even_for_a_plain_token_that_took_no_time() {
    let costs = DraftRoundCosts::default();
    costs.record_round(Duration::from_millis(38));
    costs.record_plain_token(Duration::ZERO);
    assert_eq!(costs.break_even_tokens_a_round(), None);
}

#[test]
fn should_move_a_tenth_of_the_way_to_each_new_step() {
    let costs = DraftRoundCosts::default();
    costs.record_plain_token(Duration::from_millis(20));
    costs.record_round(Duration::from_millis(40));
    costs.record_round(Duration::from_millis(60));
    let break_even = costs
        .break_even_tokens_a_round()
        .expect("both costs are timed");
    assert!(
        (break_even - 2.1).abs() < 1e-9,
        "42 ms a round over 20 ms a token, got {break_even}"
    );
}

/// 40 ms a round over 10 ms a token: a round breaks even at four tokens,
/// with enough plain-token samples for lockout decisions to be settled.
fn costs_breaking_even_at_four_tokens() -> DraftRoundCosts {
    let costs = DraftRoundCosts::default();
    costs.record_round(Duration::from_millis(40));
    for _ in 0..8 {
        costs.record_plain_token(Duration::from_millis(10));
    }
    costs
}

#[test]
fn should_try_rounds_while_nothing_is_known_about_them() {
    assert!(DraftRoundCosts::default().should_a_reply_try_rounds());
    assert!(costs_breaking_even_at_four_tokens().should_a_reply_try_rounds());
}

#[test]
fn should_try_rounds_when_they_have_decided_about_the_break_even() {
    let costs = costs_breaking_even_at_four_tokens();
    costs.record_tokens_a_round(3.7);
    assert!(costs.should_a_reply_try_rounds());
}

#[test]
fn should_not_try_rounds_that_never_decided_near_the_break_even() {
    let costs = costs_breaking_even_at_four_tokens();
    costs.record_tokens_a_round(2.5);
    costs.record_tokens_a_round(1.9);
    assert!(!costs.should_a_reply_try_rounds());
}

#[test]
fn should_try_again_after_sixteen_replies_without_rounds() {
    let costs = costs_breaking_even_at_four_tokens();
    costs.record_tokens_a_round(2.5);
    costs.record_tokens_a_round(2.4);
    let mut tries = Vec::new();
    for _ in 0..32 {
        tries.push(costs.should_a_reply_try_rounds());
    }
    assert_eq!(tries.iter().filter(|tried| **tried).count(), 2);
    assert!(tries[15] && tries[31]);
}

#[test]
fn should_not_lock_out_rounds_after_single_warmup_plain_token_or_single_count() {
    let single_plain_sample = DraftRoundCosts::default();
    single_plain_sample.record_round(Duration::from_millis(77));
    single_plain_sample.record_plain_token(Duration::from_millis(33));
    single_plain_sample.record_tokens_a_round(1.625);
    single_plain_sample.record_tokens_a_round(1.625);
    assert!(
        single_plain_sample.should_a_reply_try_rounds(),
        "a single plain-token timing sample must not lock out future replies"
    );

    let single_round_count = costs_breaking_even_at_four_tokens();
    single_round_count.record_tokens_a_round(1.625);
    assert!(
        single_round_count.should_a_reply_try_rounds(),
        "a single warmup 16-round count must not lock out the next reply"
    );
}

#[test]
fn should_clear_all_timing_and_lockout_state_on_reset() {
    let costs = costs_breaking_even_at_four_tokens();
    costs.record_tokens_a_round(2.5);
    costs.record_tokens_a_round(1.9);
    assert!(!costs.should_a_reply_try_rounds());

    costs.reset();

    assert_eq!(costs.plain_token_milliseconds(), None);
    assert_eq!(costs.round_milliseconds(), None);
    assert_eq!(costs.break_even_tokens_a_round(), None);
    assert!(costs.should_a_reply_try_rounds());
}

#[test]
fn should_winsorize_upward_stall_spikes_and_heal_downward_from_cold_samples() {
    let costs = DraftRoundCosts::default();
    costs.record_plain_token(Duration::from_millis(16));
    costs.record_round(Duration::from_millis(30));

    // A single 5,000 ms preemption stall must be capped at 1.5x (45 ms -> +1.5 ms EMA)
    // rather than spiking round_milliseconds to ~530 ms and locking out future replies.
    costs.record_round(Duration::from_millis(5_000));
    let after_stall_ms = costs.round_milliseconds().expect("round timed");
    assert!(
        (after_stall_ms - 31.5).abs() < 1e-6,
        "expected winsorized 31.5 ms after 5 s stall, got {after_stall_ms}"
    );

    // Cold 150 ms initial plain-token sample heals rapidly downward on steady 16 ms tokens.
    let cold_costs = DraftRoundCosts::default();
    cold_costs.record_plain_token(Duration::from_millis(150));
    cold_costs.record_plain_token(Duration::from_millis(16));
    let healed_ms = cold_costs.plain_token_milliseconds().expect("plain timed");
    assert!(
        healed_ms < 90.0,
        "expected fast downward recovery from cold 150 ms plain sample, got {healed_ms}"
    );
}

#[test]
fn should_clear_stale_round_latency_when_lockout_retries_and_mark_stale_plain_timing() {
    let costs = costs_breaking_even_at_four_tokens();
    costs.record_tokens_a_round(2.5);
    costs.record_tokens_a_round(2.4);

    for _ in 0..15 {
        assert!(!costs.should_a_reply_try_rounds());
        assert!(costs.round_milliseconds().is_some());
    }
    // The 16th reply retries and re-seeds round latency on its first fresh
    // non-zero round instead of blending into stale 40 ms pre-lockout residue.
    assert!(costs.should_a_reply_try_rounds());
    // Negative: a zero-duration observation must not consume the retry re-seed.
    costs.record_round(Duration::ZERO);
    costs.record_round(Duration::from_millis(22));
    let refreshed_ms = costs.round_milliseconds().expect("re-seeded round");
    assert!(
        (refreshed_ms - 22.0).abs() < 1e-6,
        "expected fresh 22.0 ms after retry re-seed, got {refreshed_ms}"
    );

    // Plain-token staleness advances across long drafting streaks and resets on plain timing.
    assert!(!costs.plain_token_timing_is_stale());
    for _ in 0..256 {
        costs.record_round(Duration::from_millis(25));
    }
    assert!(costs.plain_token_timing_is_stale());
    costs.record_plain_token(Duration::from_millis(18));
    assert!(!costs.plain_token_timing_is_stale());
}

#[test]
fn should_reset_timings_only_on_meaningful_expert_cache_capacity_shifts() {
    let mib = 1024 * 1024;
    let gib = 1024 * mib;
    // Boundary: zero capacity never divides or triggers reset.
    assert!(!should_reset_for_expert_cache_capacity_change(0, 0));
    // Negative: delta below 256 MiB or below 10% does not thrash timings.
    assert!(!should_reset_for_expert_cache_capacity_change(
        2 * gib,
        2 * gib + 255 * mib
    ));
    assert!(!should_reset_for_expert_cache_capacity_change(
        10 * gib,
        10 * gib + 512 * mib
    ));
    // Positive: exact >=256 MiB and >=10% shift resets both drop and growth.
    assert!(should_reset_for_expert_cache_capacity_change(
        2 * gib,
        2 * gib + 256 * mib
    ));
    assert!(should_reset_for_expert_cache_capacity_change(
        10 * gib,
        9 * gib
    ));

    let costs = costs_breaking_even_at_four_tokens();
    costs.record_tokens_a_round(2.0);
    costs.record_tokens_a_round(2.0);
    assert!(!costs.note_writing_reply_expert_cache_capacity(8 * gib));
    assert!(!costs.note_writing_reply_expert_cache_capacity(8 * gib + 128 * mib));
    assert!(costs.note_writing_reply_expert_cache_capacity(6 * gib));
    assert_eq!(costs.break_even_tokens_a_round(), None);
    assert!(costs.should_a_reply_try_rounds());
}
