//! Whether a reply's draft rounds are paying, decided inside the reply.
//!
//! A hosted drafter must never make a reply slower than it would be
//! without one (issue #2330), and whether rounds pay depends on what is
//! being written: on a 35B-A3B at a 16 GB limit they write real source 29%
//! faster (64.3 against 49.7 tokens a second). A round costs the same
//! whatever it keeps, a draft and a several-row pass, so what decides it is
//! the tokens a round decides: 2.45 on that source, with the break-even
//! near 2.1. Text the drafter predicts less well falls under it.
//!
//! So a reply counts the tokens its rounds decide and compares them with
//! the break-even its model has measured (`DraftRoundCosts`): the smoothed
//! time of a round over the smoothed time of a plain token. After two
//! counts in a row below it, the rest of the reply is written plain. A
//! reply cannot time the two against
//! each other itself: over a dozen tokens either reads anywhere from 15 to
//! 39 ms a token, more than the difference being decided.
//!
//! Until the model has timed a plain token there is no break-even to judge a
//! count by. The reply then writes plain tokens only until one is timed
//! (`TimingPlainTokens`) and goes back to rounds, which resume because its
//! plain tokens keep the drafter's taps current (`draft_tree_reply_drafting`).
//! Stopping for good on such a count would leave a cold first reply plain from
//! its first token, because a reply that writes plain tokens never counts its
//! rounds again to find a later count above the break-even.

use std::time::Instant;

use crate::qwen3_5_text::model::draft_round_costs::DraftRoundCosts;

/// Reply tokens before a plain token's time counts, and rounds before a
/// round's does: the first of either after a prompt are slow while the
/// `astro_expert_cache` fills for the reply.
const SETTLING_REPLY_TOKEN_COUNT: u32 = 48;
const SETTLING_ROUND_COUNT: u32 = 8;
/// Rounds counted for each decision.
const ROUNDS_A_DECISION: u32 = 16;
/// Counts in a row that must fall short of the break-even before a reply
/// goes back to plain tokens for good. On a 35B-A3B at a 16 GB limit code
/// keeps 2.45 tokens a round against a break-even near 2.0, yet one count
/// of sixteen rounds in about three fell short; stopping on it left the
/// reply at 53 to 54 tokens a second where rounds throughout wrote 65 to
/// 70. A reply that stays under the break-even still stops after two.
const SHORT_COUNTS_BEFORE_STOPPING: u32 = 2;

/// What a reply's next forward should be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::qwen3_5_text::inference_execution) enum NextReplyStep {
    Round,
    /// Rounds are stopped: this token is plain.
    PlainToken,
}

/// Where a reply's rounds stand. Only `Drafting` runs rounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum PayoffPhase {
    /// Rounds run, and the reply counts what they decide.
    #[default]
    Drafting,
    /// Plain tokens run until one is timed, so that the model has the
    /// break-even a count needs; then the rounds resume.
    TimingPlainTokens,
    /// Rounds fell short of the break-even `SHORT_COUNTS_BEFORE_STOPPING`
    /// counts in a row: plain tokens for the rest of the reply.
    WritingPlainTokens,
}

/// One reply's count of what its rounds decide.
#[derive(Debug, Default)]
pub(in crate::qwen3_5_text::inference_execution) struct DraftRoundPayoff {
    phase: PayoffPhase,
    reply_token_count: u32,
    round_count: u32,
    rounds_since_the_last_decision: u32,
    tokens_since_the_last_decision: u32,
    short_counts_in_a_row: u32,
    step_started_at: Option<Instant>,
}

impl DraftRoundPayoff {
    /// Whether the reply's rounds are stopped, for now or for good. A stopped
    /// reply keeps its drafter's state, since its rounds may resume.
    pub(in crate::qwen3_5_text::inference_execution) fn has_stopped_rounds(&self) -> bool {
        self.phase != PayoffPhase::Drafting
    }

    /// Whether the reply is only timing a plain token, and rounds will resume.
    pub(in crate::qwen3_5_text::inference_execution) fn is_timing_plain_tokens(&self) -> bool {
        self.phase == PayoffPhase::TimingPlainTokens
    }

    /// Whether the reply has gone back to plain tokens for good.
    pub(in crate::qwen3_5_text::inference_execution) fn writes_plain_tokens_for_good(
        &self,
    ) -> bool {
        self.phase == PayoffPhase::WritingPlainTokens
    }

    /// Called where the reply is about to run a forward: closes the step
    /// before it, which decided `tokens_decided_by_the_last_step` reply
    /// tokens, and says what the next forward should be.
    pub(in crate::qwen3_5_text::inference_execution) fn next_step(
        &mut self,
        now: Instant,
        tokens_decided_by_the_last_step: u32,
        costs: &DraftRoundCosts,
    ) -> NextReplyStep {
        self.close_the_last_step(now, tokens_decided_by_the_last_step, costs);
        self.settle_the_phase(costs);
        self.step_started_at = Some(now);
        if self.has_stopped_rounds() {
            NextReplyStep::PlainToken
        } else {
            NextReplyStep::Round
        }
    }

    fn settle_the_phase(&mut self, costs: &DraftRoundCosts) {
        match self.phase {
            PayoffPhase::Drafting => {
                if self.rounds_since_the_last_decision >= ROUNDS_A_DECISION {
                    self.count_the_rounds_since_the_last_decision(costs);
                }
            }
            PayoffPhase::TimingPlainTokens => {
                if costs.break_even_tokens_a_round().is_some() {
                    self.phase = PayoffPhase::Drafting;
                    // Short counts from before the break-even was known do not
                    // count toward stopping the rounds that resume now.
                    self.short_counts_in_a_row = 0;
                    self.start_a_new_count();
                    tracing::info!(
                        break_even_tokens_a_round = ?costs.break_even_tokens_a_round(),
                        plain_token_milliseconds = ?costs.plain_token_milliseconds(),
                        "a reply timed a plain token; its draft rounds resume"
                    );
                }
            }
            PayoffPhase::WritingPlainTokens => {}
        }
    }

    fn count_the_rounds_since_the_last_decision(&mut self, costs: &DraftRoundCosts) {
        let tokens_a_round = f64::from(self.tokens_since_the_last_decision)
            / f64::from(self.rounds_since_the_last_decision);
        costs.record_tokens_a_round(tokens_a_round);
        let Some(break_even) = costs.break_even_tokens_a_round() else {
            self.phase = PayoffPhase::TimingPlainTokens;
            self.start_a_new_count();
            tracing::info!(
                tokens_a_round,
                "a reply's first count has no plain token time yet; its draft rounds stop to time one"
            );
            return;
        };
        if tokens_a_round > break_even {
            self.short_counts_in_a_row = 0;
        } else {
            self.short_counts_in_a_row += 1;
            if self.short_counts_in_a_row >= SHORT_COUNTS_BEFORE_STOPPING {
                self.phase = PayoffPhase::WritingPlainTokens;
            }
        }
        // One line every sixteen rounds names what the reply decided
        // and the figures it decided by.
        tracing::info!(
            tokens_a_round,
            break_even_tokens_a_round = break_even,
            round_milliseconds = ?costs.round_milliseconds(),
            plain_token_milliseconds = ?costs.plain_token_milliseconds(),
            keeps_drafting = !self.writes_plain_tokens_for_good(),
            "a reply counted what its draft rounds decided"
        );
        self.start_a_new_count();
    }

    fn start_a_new_count(&mut self) {
        self.rounds_since_the_last_decision = 0;
        self.tokens_since_the_last_decision = 0;
    }

    /// Closes the step that ran under the phase it had when it was decided,
    /// which is the phase this runs before `settle_the_phase` changes it.
    fn close_the_last_step(
        &mut self,
        now: Instant,
        decided_token_count: u32,
        costs: &DraftRoundCosts,
    ) {
        let Some(step_started_at) = self.step_started_at.take() else {
            return;
        };
        let elapsed = now.saturating_duration_since(step_started_at);
        self.reply_token_count += decided_token_count;
        if self.has_stopped_rounds() {
            if self.reply_token_count > SETTLING_REPLY_TOKEN_COUNT {
                costs.record_plain_token(elapsed);
            }
            return;
        }
        self.round_count += 1;
        if self.round_count > SETTLING_ROUND_COUNT {
            costs.record_round(elapsed);
            self.rounds_since_the_last_decision += 1;
            self.tokens_since_the_last_decision += decided_token_count;
        }
    }
}

#[cfg(test)]
#[path = "draft_round_payoff_tests.rs"]
mod tests;
