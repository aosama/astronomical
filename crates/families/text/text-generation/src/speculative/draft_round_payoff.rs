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
//! the break-even its model has measured (via [`DraftRoundCostLedger`]): the
//! smoothed time of a round over the smoothed time of a plain token. After two
//! counts in a row below it, the reply steps down to plain tokens for a
//! bounded cooldown (`64 -> 128 -> 256` tokens) and then re-probes DFlash2,
//! rather than disabling drafting permanently for the rest of a long reply
//! after one high-entropy paragraph (#3441). If the plain-token baseline has
//! grown stale over long context growth, one plain token is timed first so
//! the decision compares against current hardware speed.
//!
//! Until the model has timed a plain token there is no break-even to judge a
//! count by. The reply then writes plain tokens only until one is timed
//! (`TimingPlainTokens`) and goes back to rounds, which resume because its
//! plain tokens keep the drafter's taps current.

use std::time::{Duration, Instant};

/// Minimal model-level timing ledger read and updated by [`DraftRoundPayoff`].
pub trait DraftRoundCostLedger {
    fn record_plain_token(&self, elapsed: Duration);
    fn plain_token_sample_count(&self) -> u32;
    fn plain_token_timing_is_stale(&self) -> bool;
    fn record_round(&self, elapsed: Duration);
    fn record_tokens_a_round(&self, tokens_a_round: f64);
    fn round_milliseconds(&self) -> Option<f64>;
    fn plain_token_milliseconds(&self) -> Option<f64>;
    fn break_even_tokens_a_round(&self) -> Option<f64>;
}

/// Reply tokens before a plain token's time counts, and rounds before a
/// round's does: the first of either after a prompt are slow while the
/// `astro_expert_cache` fills for the reply.
const SETTLING_REPLY_TOKEN_COUNT: u32 = 48;
const SETTLING_ROUND_COUNT: u32 = 8;
/// Rounds counted for each decision.
const ROUNDS_A_DECISION: u32 = 16;
/// Counts in a row that must fall short of the break-even before a reply
/// cools down on plain tokens. On a 35B-A3B at a 16 GB limit code keeps 2.45
/// tokens a round against a break-even near 2.0, yet one count of sixteen
/// rounds in about three fell short; stopping on it left the reply at 53 to 54
/// tokens a second where rounds throughout wrote 65 to 70.
const SHORT_COUNTS_BEFORE_STOPPING: u32 = 2;
/// Plain tokens written on the first cooldown before re-probing DFlash2;
/// consecutive unsuccessful probes double up to `MAXIMUM_COOLDOWN_PLAIN_TOKENS`.
const INITIAL_COOLDOWN_PLAIN_TOKENS: u32 = 64;
const MAXIMUM_COOLDOWN_PLAIN_TOKENS: u32 = 256;
/// Trailing plain tokens of a cooldown that capture target taps so the drafter
/// resumes with contiguous context. Matches `INITIAL_COOLDOWN_PLAIN_TOKENS` so
/// a first short cooldown preserves the drafter's full sliding window unbroken.
const COOLDOWN_TAP_WARMUP_TOKENS: u32 = 64;

/// What a reply's next forward should be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NextReplyStep {
    Round,
    /// Rounds are paused: this token is plain.
    PlainToken,
}

/// Where a reply's rounds stand. Only `Drafting` runs rounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum PayoffPhase {
    /// Rounds run, and the reply counts what they decide.
    #[default]
    Drafting,
    /// Plain tokens run until `DraftRoundCostLedger::plain_token_sample_count`
    /// advances past `plain_sample_count_before_timing`; then rounds resume.
    TimingPlainTokens {
        plain_sample_count_before_timing: u32,
    },
    /// Rounds fell short of the break-even: write plain tokens for
    /// `remaining_plain_tokens` steps, refreshing plain-token latency and
    /// capturing warmup taps before re-probing DFlash2 (#3441).
    CoolingDown { remaining_plain_tokens: u32 },
}

/// One reply's count of what its rounds decide.
#[derive(Debug, Default)]
pub struct DraftRoundPayoff {
    phase: PayoffPhase,
    reply_token_count: u32,
    round_count: u32,
    rounds_since_the_last_decision: u32,
    tokens_since_the_last_decision: u32,
    short_counts_in_a_row: u32,
    consecutive_cooldown_count: u32,
    step_started_at: Option<Instant>,
}

impl DraftRoundPayoff {
    /// Whether the reply's rounds are paused (timing a plain token or cooling down).
    #[must_use]
    pub fn has_stopped_rounds(&self) -> bool {
        self.phase != PayoffPhase::Drafting
    }

    /// Whether the reply is only timing a plain token, and rounds will resume immediately.
    #[cfg(test)]
    pub fn is_timing_plain_tokens(&self) -> bool {
        matches!(self.phase, PayoffPhase::TimingPlainTokens { .. })
    }

    /// Whether the reply is currently in a bounded plain-decode cooldown.
    #[must_use]
    pub fn is_cooling_down(&self) -> bool {
        matches!(self.phase, PayoffPhase::CoolingDown { .. })
    }

    /// Whether a plain forward executed in the current phase should capture
    /// target taps for the drafter so resuming rounds see contiguous context.
    #[must_use]
    pub fn should_capture_plain_token_taps(&self) -> bool {
        match self.phase {
            PayoffPhase::TimingPlainTokens { .. } => true,
            PayoffPhase::CoolingDown {
                remaining_plain_tokens,
            } => remaining_plain_tokens <= COOLDOWN_TAP_WARMUP_TOKENS,
            PayoffPhase::Drafting => false,
        }
    }

    /// Whether entering the current cooldown skips tap capture at first, so
    /// retained drafter KV slabs can be freed without losing `dynamic_shortlist`.
    #[must_use]
    pub fn should_release_drafter_context_for_cooldown(&self) -> bool {
        matches!(
            self.phase,
            PayoffPhase::CoolingDown {
                remaining_plain_tokens,
            } if remaining_plain_tokens > COOLDOWN_TAP_WARMUP_TOKENS
        )
    }

    /// Called where the reply is about to run a forward: closes the step
    /// before it, which decided `tokens_decided_by_the_last_step` reply
    /// tokens, and says what the next forward should be.
    ///
    /// When `measured_step_elapsed` is `Some`, it records the exact stage
    /// execution time (excluding queue draining or streaming backpressure)
    /// instead of wall-clock inter-step elapsed time.
    pub fn next_step<Costs: DraftRoundCostLedger>(
        &mut self,
        now: Instant,
        tokens_decided_by_the_last_step: u32,
        measured_step_elapsed: Option<Duration>,
        costs: &Costs,
    ) -> NextReplyStep {
        self.close_the_last_step(
            now,
            tokens_decided_by_the_last_step,
            measured_step_elapsed,
            costs,
        );
        self.settle_the_phase(costs);
        self.step_started_at = Some(now);
        if self.has_stopped_rounds() {
            NextReplyStep::PlainToken
        } else {
            NextReplyStep::Round
        }
    }

    fn settle_the_phase<Costs: DraftRoundCostLedger>(&mut self, costs: &Costs) {
        match self.phase {
            PayoffPhase::Drafting => {
                if self.rounds_since_the_last_decision >= ROUNDS_A_DECISION {
                    self.count_the_rounds_since_the_last_decision(costs);
                }
            }
            PayoffPhase::TimingPlainTokens {
                plain_sample_count_before_timing,
            } => {
                let has_new_plain_sample =
                    costs.plain_token_sample_count() > plain_sample_count_before_timing;
                if has_new_plain_sample && costs.break_even_tokens_a_round().is_some() {
                    self.resume_drafting_from_pause();
                    tracing::info!(
                        break_even_tokens_a_round = ?costs.break_even_tokens_a_round(),
                        plain_token_milliseconds = ?costs.plain_token_milliseconds(),
                        "a reply timed a plain token; its draft rounds resume"
                    );
                }
            }
            PayoffPhase::CoolingDown {
                remaining_plain_tokens,
            } => {
                if remaining_plain_tokens == 0 {
                    self.resume_drafting_from_pause();
                    tracing::info!(
                        break_even_tokens_a_round = ?costs.break_even_tokens_a_round(),
                        plain_token_milliseconds = ?costs.plain_token_milliseconds(),
                        consecutive_cooldown_count = self.consecutive_cooldown_count,
                        "a reply's plain cooldown ended; its draft rounds resume"
                    );
                }
            }
        }
    }

    fn resume_drafting_from_pause(&mut self) {
        self.phase = PayoffPhase::Drafting;
        self.short_counts_in_a_row = 0;
        self.start_a_new_count();
    }

    fn count_the_rounds_since_the_last_decision<Costs: DraftRoundCostLedger>(
        &mut self,
        costs: &Costs,
    ) {
        let tokens_a_round = f64::from(self.tokens_since_the_last_decision)
            / f64::from(self.rounds_since_the_last_decision);
        costs.record_tokens_a_round(tokens_a_round);
        let Some(break_even) = costs.break_even_tokens_a_round() else {
            self.enter_plain_token_timing(costs);
            tracing::info!(
                tokens_a_round,
                "a reply's first count has no plain token time yet; its draft rounds stop to time one"
            );
            return;
        };
        if tokens_a_round > break_even {
            self.short_counts_in_a_row = 0;
            self.consecutive_cooldown_count = 0;
        } else {
            self.handle_short_decision_window(costs);
        }
        // One line every sixteen rounds names what the reply decided
        // and the figures it decided by.
        tracing::info!(
            tokens_a_round,
            break_even_tokens_a_round = break_even,
            round_milliseconds = ?costs.round_milliseconds(),
            plain_token_milliseconds = ?costs.plain_token_milliseconds(),
            keeps_drafting = !self.has_stopped_rounds(),
            "a reply counted what its draft rounds decided"
        );
        self.start_a_new_count();
    }

    fn handle_short_decision_window<Costs: DraftRoundCostLedger>(&mut self, costs: &Costs) {
        self.short_counts_in_a_row += 1;
        // Re-probes after an earlier cooldown already have evidence of a low
        // stretch, so one short window re-enters cooldown with backed-off width.
        let required_short_counts = if self.consecutive_cooldown_count > 0 {
            1
        } else {
            SHORT_COUNTS_BEFORE_STOPPING
        };
        if self.short_counts_in_a_row < required_short_counts {
            return;
        }
        if costs.plain_token_timing_is_stale() {
            // Refresh the plain-token baseline at the current context length
            // before pausing rounds so context-growth slowdown does not cause
            // a false cutoff against an old short-context plain measurement.
            self.enter_plain_token_timing(costs);
            return;
        }
        let cooldown_tokens = cooldown_tokens_for_streak(self.consecutive_cooldown_count);
        self.consecutive_cooldown_count = self.consecutive_cooldown_count.saturating_add(1);
        self.phase = PayoffPhase::CoolingDown {
            remaining_plain_tokens: cooldown_tokens,
        };
    }

    fn enter_plain_token_timing<Costs: DraftRoundCostLedger>(&mut self, costs: &Costs) {
        self.phase = PayoffPhase::TimingPlainTokens {
            plain_sample_count_before_timing: costs.plain_token_sample_count(),
        };
        self.start_a_new_count();
    }

    fn start_a_new_count(&mut self) {
        self.rounds_since_the_last_decision = 0;
        self.tokens_since_the_last_decision = 0;
    }

    /// Closes the step that ran under the phase it had when it was decided,
    /// which is the phase this runs before `settle_the_phase` changes it.
    fn close_the_last_step<Costs: DraftRoundCostLedger>(
        &mut self,
        now: Instant,
        decided_token_count: u32,
        measured_step_elapsed: Option<Duration>,
        costs: &Costs,
    ) {
        let Some(step_started_at) = self.step_started_at.take() else {
            return;
        };
        let elapsed =
            measured_step_elapsed.unwrap_or_else(|| now.saturating_duration_since(step_started_at));
        self.reply_token_count += decided_token_count;
        if self.has_stopped_rounds() {
            if self.reply_token_count > SETTLING_REPLY_TOKEN_COUNT {
                costs.record_plain_token(elapsed);
            }
            if let PayoffPhase::CoolingDown {
                remaining_plain_tokens,
            } = &mut self.phase
            {
                *remaining_plain_tokens = remaining_plain_tokens.saturating_sub(1);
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

fn cooldown_tokens_for_streak(consecutive_cooldown_count: u32) -> u32 {
    let shift = consecutive_cooldown_count.min(4);
    INITIAL_COOLDOWN_PLAIN_TOKENS
        .saturating_mul(1_u32 << shift)
        .min(MAXIMUM_COOLDOWN_PLAIN_TOKENS)
}

#[cfg(test)]
#[path = "draft_round_payoff_tests.rs"]
mod tests;
