use std::time::{Duration, Instant};

use super::{
    COOLDOWN_TAP_WARMUP_TOKENS, DraftRoundPayoff, INITIAL_COOLDOWN_PLAIN_TOKENS,
    MAXIMUM_COOLDOWN_PLAIN_TOKENS, NextReplyStep, ROUNDS_A_DECISION, SETTLING_REPLY_TOKEN_COUNT,
    SETTLING_ROUND_COUNT, SHORT_COUNTS_BEFORE_STOPPING,
};
use crate::qwen3_5_text::model::draft_round_costs::DraftRoundCosts;

const ROUND: Duration = Duration::from_millis(38);
const PLAIN_TOKEN: Duration = Duration::from_millis(18);

/// A model that has timed both: 38 ms a round over 18 ms a token, so a
/// round breaks even at 2.11 tokens.
fn measured_costs() -> DraftRoundCosts {
    let costs = DraftRoundCosts::default();
    costs.record_round(ROUND);
    costs.record_plain_token(PLAIN_TOKEN);
    costs
}

/// Runs `round_count` rounds of `tokens_a_round`, each `round_duration` long,
/// on a clock of its own, and returns the step asked for after them with the
/// clock's reading there. Later steps must be timed from that clock, since a
/// step's time is measured from the instant it started.
fn timeline_after_rounds(
    payoff: &mut DraftRoundPayoff,
    costs: &DraftRoundCosts,
    round_count: u32,
    tokens_a_round: u32,
    round_duration: Duration,
) -> (NextReplyStep, Instant) {
    let mut now = Instant::now();
    let mut next_step = payoff.next_step(now, 0, None, costs);
    for _ in 0..round_count {
        assert_eq!(next_step, NextReplyStep::Round);
        now += round_duration;
        next_step = payoff.next_step(now, tokens_a_round, Some(round_duration), costs);
    }
    (next_step, now)
}

fn step_after_rounds(
    payoff: &mut DraftRoundPayoff,
    costs: &DraftRoundCosts,
    round_count: u32,
    tokens_a_round: u32,
) -> NextReplyStep {
    timeline_after_rounds(payoff, costs, round_count, tokens_a_round, ROUND).0
}

#[test]
fn should_keep_drafting_when_rounds_decide_more_than_the_break_even() {
    let mut payoff = DraftRoundPayoff::default();
    let next_step = step_after_rounds(
        &mut payoff,
        &measured_costs(),
        SETTLING_ROUND_COUNT + 3 * ROUNDS_A_DECISION,
        3,
    );
    assert_eq!(next_step, NextReplyStep::Round);
    assert!(!payoff.has_stopped_rounds());
}

#[test]
fn should_enter_bounded_cooldown_when_rounds_decide_fewer_than_the_break_even() {
    let mut payoff = DraftRoundPayoff::default();
    let next_step = step_after_rounds(
        &mut payoff,
        &measured_costs(),
        SETTLING_ROUND_COUNT + SHORT_COUNTS_BEFORE_STOPPING * ROUNDS_A_DECISION,
        2,
    );
    assert_eq!(next_step, NextReplyStep::PlainToken);
    assert!(payoff.is_cooling_down());
    assert!(payoff.should_capture_plain_token_taps());
    assert!(!payoff.should_release_drafter_context_for_cooldown());
}

#[test]
fn should_not_decide_before_the_settling_rounds_and_a_full_count() {
    let mut payoff = DraftRoundPayoff::default();
    let next_step = step_after_rounds(
        &mut payoff,
        &measured_costs(),
        SETTLING_ROUND_COUNT + ROUNDS_A_DECISION - 1,
        1,
    );
    assert_eq!(next_step, NextReplyStep::Round);
}

#[test]
fn should_keep_drafting_after_a_single_short_count() {
    let mut payoff = DraftRoundPayoff::default();
    let next_step = step_after_rounds(
        &mut payoff,
        &measured_costs(),
        SETTLING_ROUND_COUNT + ROUNDS_A_DECISION,
        1,
    );
    assert_eq!(next_step, NextReplyStep::Round);
    assert!(!payoff.has_stopped_rounds());
}

#[test]
fn should_count_rounds_that_decide_exactly_the_break_even_as_short() {
    // 36 ms a round over 18 ms a token is exactly 2.0 tokens a round, and the
    // rounds here take 36 ms too, so the smoothed break-even stays at 2.0.
    let round_duration = Duration::from_millis(36);
    let costs = DraftRoundCosts::default();
    costs.record_round(round_duration);
    costs.record_plain_token(PLAIN_TOKEN);
    let mut payoff = DraftRoundPayoff::default();
    let (next_step, _) = timeline_after_rounds(
        &mut payoff,
        &costs,
        SETTLING_ROUND_COUNT + SHORT_COUNTS_BEFORE_STOPPING * ROUNDS_A_DECISION,
        2,
        round_duration,
    );
    assert_eq!(next_step, NextReplyStep::PlainToken);
    assert!(payoff.is_cooling_down());
}

#[test]
fn should_stop_its_rounds_to_time_a_plain_token_when_the_model_has_timed_none() {
    let costs = DraftRoundCosts::default();
    let mut payoff = DraftRoundPayoff::default();
    let next_step = step_after_rounds(
        &mut payoff,
        &costs,
        SETTLING_ROUND_COUNT + ROUNDS_A_DECISION,
        4,
    );
    assert_eq!(next_step, NextReplyStep::PlainToken);
    assert_eq!(costs.break_even_tokens_a_round(), None);
    assert!(payoff.has_stopped_rounds());
    assert!(payoff.is_timing_plain_tokens());
    assert!(!payoff.is_cooling_down());
}

#[test]
fn should_resume_rounds_once_a_plain_token_is_timed() {
    let costs = DraftRoundCosts::default();
    let mut payoff = DraftRoundPayoff::default();
    let (next_step, decided_at) = timeline_after_rounds(
        &mut payoff,
        &costs,
        SETTLING_ROUND_COUNT + ROUNDS_A_DECISION,
        4,
        ROUND,
    );
    assert_eq!(next_step, NextReplyStep::PlainToken);
    // The reply is far past the settling tokens, so the plain token that
    // just ran is timed, and the model has its break-even.
    let plain_token_ends_at = decided_at + PLAIN_TOKEN;
    assert_eq!(
        payoff.next_step(plain_token_ends_at, 1, None, &costs),
        NextReplyStep::Round
    );
    assert!(costs.break_even_tokens_a_round().is_some());
    assert!(!payoff.has_stopped_rounds());
}

#[test]
fn should_time_no_plain_token_before_the_reply_has_settled() {
    let costs = DraftRoundCosts::default();
    let mut payoff = DraftRoundPayoff::default();
    // One token a round keeps the reply under the settling count, so the
    // plain tokens after the stop are not timed until it passes.
    let (next_step, mut now) = timeline_after_rounds(
        &mut payoff,
        &costs,
        SETTLING_ROUND_COUNT + ROUNDS_A_DECISION,
        1,
        ROUND,
    );
    assert_eq!(next_step, NextReplyStep::PlainToken);
    let plain_tokens_until_the_timed_one =
        SETTLING_REPLY_TOKEN_COUNT + 1 - (SETTLING_ROUND_COUNT + ROUNDS_A_DECISION);
    for _ in 1..plain_tokens_until_the_timed_one {
        now += PLAIN_TOKEN;
        assert_eq!(
            payoff.next_step(now, 1, None, &costs),
            NextReplyStep::PlainToken
        );
        assert_eq!(costs.plain_token_milliseconds(), None);
    }
    now += PLAIN_TOKEN;
    assert_eq!(payoff.next_step(now, 1, None, &costs), NextReplyStep::Round);
    assert!(costs.plain_token_milliseconds().is_some());
}

#[test]
fn should_reprobe_after_bounded_cooldown_and_back_off_exponentially_when_still_short() {
    let costs = measured_costs();
    let mut payoff = DraftRoundPayoff::default();
    let (step, mut now) = timeline_after_rounds(
        &mut payoff,
        &costs,
        SETTLING_ROUND_COUNT + SHORT_COUNTS_BEFORE_STOPPING * ROUNDS_A_DECISION,
        1,
        ROUND,
    );
    assert_eq!(step, NextReplyStep::PlainToken);
    assert!(payoff.is_cooling_down());

    // First cooldown runs exactly INITIAL_COOLDOWN_PLAIN_TOKENS (64) plain steps,
    // capturing taps throughout so the drafter resumes with full sliding context.
    for _ in 1..INITIAL_COOLDOWN_PLAIN_TOKENS {
        assert!(payoff.should_capture_plain_token_taps());
        now += PLAIN_TOKEN;
        assert_eq!(
            payoff.next_step(now, 1, None, &costs),
            NextReplyStep::PlainToken
        );
    }
    now += PLAIN_TOKEN;
    assert_eq!(payoff.next_step(now, 1, None, &costs), NextReplyStep::Round);
    assert!(!payoff.has_stopped_rounds());

    // One short re-probe window triggers the doubled second cooldown (128 plain tokens),
    // which releases drafter context early and resumes tap capture only for the last 64 tokens.
    let mut next_step = NextReplyStep::Round;
    for _ in 0..ROUNDS_A_DECISION {
        assert_eq!(next_step, NextReplyStep::Round);
        now += ROUND;
        next_step = payoff.next_step(now, 1, Some(ROUND), &costs);
    }
    assert_eq!(next_step, NextReplyStep::PlainToken);
    assert!(payoff.should_release_drafter_context_for_cooldown());
    assert!(!payoff.should_capture_plain_token_taps());
    let second_cooldown = INITIAL_COOLDOWN_PLAIN_TOKENS * 2;
    for plain_index in 1..second_cooldown {
        let expected_capture = (second_cooldown - plain_index) <= COOLDOWN_TAP_WARMUP_TOKENS;
        now += PLAIN_TOKEN;
        assert_eq!(
            payoff.next_step(now, 1, None, &costs),
            NextReplyStep::PlainToken
        );
        assert_eq!(payoff.should_capture_plain_token_taps(), expected_capture);
    }
    now += PLAIN_TOKEN;
    assert_eq!(payoff.next_step(now, 1, None, &costs), NextReplyStep::Round);

    // A good window resets the cooldown streak back to the initial width.
    for _ in 0..ROUNDS_A_DECISION {
        now += ROUND;
        assert_eq!(
            payoff.next_step(now, 4, Some(ROUND), &costs),
            NextReplyStep::Round
        );
    }
    assert_eq!(
        super::cooldown_tokens_for_streak(10),
        MAXIMUM_COOLDOWN_PLAIN_TOKENS
    );
}

#[test]
fn should_refresh_stale_plain_token_timing_before_cooling_down() {
    let costs = measured_costs();
    let mut payoff = DraftRoundPayoff::default();
    let mut now = Instant::now();
    let mut next_step = payoff.next_step(now, 0, None, &costs);
    // Run 256+ good rounds so plain-token timing becomes stale (simulating long context growth).
    for _ in 0..(SETTLING_ROUND_COUNT + 272) {
        assert_eq!(next_step, NextReplyStep::Round);
        now += ROUND;
        next_step = payoff.next_step(now, 3, Some(ROUND), &costs);
    }
    assert!(costs.plain_token_timing_is_stale());

    // Two short counts must trigger a 1-token plain refresh first instead of cooling down immediately.
    for _ in 0..(SHORT_COUNTS_BEFORE_STOPPING * ROUNDS_A_DECISION) {
        assert_eq!(next_step, NextReplyStep::Round);
        now += ROUND;
        next_step = payoff.next_step(now, 2, Some(ROUND), &costs);
    }
    assert_eq!(next_step, NextReplyStep::PlainToken);
    assert!(payoff.is_timing_plain_tokens());
    assert!(!payoff.is_cooling_down());

    // Timing one plain token at the new context latency resumes drafting immediately.
    now += Duration::from_millis(24);
    assert_eq!(payoff.next_step(now, 1, None, &costs), NextReplyStep::Round);
    assert!(!costs.plain_token_timing_is_stale());
}

#[test]
fn should_keep_drafting_after_one_short_count_followed_by_a_good_one() {
    let costs = measured_costs();
    let mut payoff = DraftRoundPayoff::default();
    let mut now = Instant::now();
    let mut next_step = payoff.next_step(now, 0, None, &costs);
    // Settling rounds, then counts of 2, 3 and 2 tokens a round against a
    // break-even of 2.11: never two short counts in a row.
    let mut tokens_by_round = vec![3; SETTLING_ROUND_COUNT as usize];
    for tokens_a_round in [2, 3, 2] {
        tokens_by_round.extend(std::iter::repeat_n(
            tokens_a_round,
            ROUNDS_A_DECISION as usize,
        ));
    }
    for tokens_a_round in tokens_by_round {
        assert_eq!(next_step, NextReplyStep::Round);
        now += ROUND;
        next_step = payoff.next_step(now, tokens_a_round, Some(ROUND), &costs);
    }
    assert_eq!(next_step, NextReplyStep::Round);
    assert!(!payoff.has_stopped_rounds());
}
