//! What a plain reply token and a draft round cost this model, as it is
//! serving now: the two figures a reply needs to tell whether its rounds
//! pay (`inference_execution::draft_round_payoff`).
//!
//! They are kept on the model, across replies, because they depend on the
//! model and the memory it was given (how many experts a token reads from
//! storage), not on what a reply says. Each is smoothed over the steps
//! that report it, so one slow step does not move a decision.

use std::cell::Cell;
use std::time::Duration;

/// The weight of one new step in a smoothed cost: a cost settles over
/// about ten steps and follows a change in a few dozen.
const NEW_STEP_WEIGHT: f64 = 0.1;
/// Caps upward latency spikes (OS preemption, slab growth, GPU contention)
/// relative to the current smoothed cost so a single transient stall cannot
/// poison `break_even_tokens_a_round` and trigger false lockouts (#3441).
const MAXIMUM_UPWARD_STEP_RATIO: f64 = 1.5;
/// When a steady-state step runs under half the current smoothed cost (for
/// example after a cold initial sample), heal downward faster than 0.1.
const FAST_DOWNWARD_RECOVERY_RATIO: f64 = 0.5;
const FAST_DOWNWARD_RECOVERY_WEIGHT: f64 = 0.5;
/// Draft rounds before a previously timed plain-token cost is considered stale
/// (context growth slows real plain decode, so comparing live rounds against a
/// short-context plain baseline inflates break-even if never refreshed).
const PLAIN_TOKEN_STALE_ROUND_COUNT: u32 = 256;

/// How far above the most tokens a round has kept the break-even may sit
/// before rounds are not tried: counts of sixteen rounds vary by about a
/// tenth between replies of one kind.
const BREAK_EVEN_TOLERANCE: f64 = 1.1;
/// Replies written plain before rounds are tried again, in case what is
/// being written now keeps more than anything before it did.
const REPLIES_BETWEEN_NEW_TRIES: u32 = 16;
/// Minimum plain-token timing samples before the break-even ratio is trusted
/// to skip drafting on a new reply. A short warmup can end with just one plain
/// token sample, whose cold-`astro_expert_cache` noise produced a bogus
/// break-even and locked out speculative decoding for the next 16 replies.
const MINIMUM_PLAIN_TOKEN_SAMPLES_FOR_LOCKOUT: u32 = 8;
/// Minimum 16-round counts before locking out future replies, so a single short
/// warmup reply with low acceptance does not suppress drafting on subsequent
/// high-acceptance replies.
const MINIMUM_ROUND_COUNTS_FOR_LOCKOUT: u32 = 2;

/// Minimum `astro_expert_cache` capacity shift (absolute bytes and relative
/// share) before smoothed plain-token and draft-round timings are reset so
/// break-even compares like with like (#2667).
const EXPERT_CACHE_CAPACITY_RESET_MIN_BYTES: u64 = 256 * 1024 * 1024;
const EXPERT_CACHE_CAPACITY_RESET_MIN_PERCENT: u64 = 10;

/// True when `astro_expert_cache` capacity shifted enough during reply writing
/// to alter residency-dependent plain-token and draft-round costs.
#[must_use]
pub const fn should_reset_for_expert_cache_capacity_change(
    previous_capacity_bytes: u64,
    current_capacity_bytes: u64,
) -> bool {
    let largest_capacity = if previous_capacity_bytes >= current_capacity_bytes {
        previous_capacity_bytes
    } else {
        current_capacity_bytes
    };
    if largest_capacity == 0 {
        return false;
    }
    let delta_bytes = previous_capacity_bytes.abs_diff(current_capacity_bytes);
    delta_bytes >= EXPERT_CACHE_CAPACITY_RESET_MIN_BYTES
        && delta_bytes.saturating_mul(100)
            >= largest_capacity.saturating_mul(EXPERT_CACHE_CAPACITY_RESET_MIN_PERCENT)
}

/// Smoothed seconds of a plain reply token and of a draft round, and the
/// most tokens a round its rounds have decided.
#[derive(Debug, Default)]
pub struct DraftRoundCosts {
    plain_token_seconds: Cell<Option<f64>>,
    plain_token_sample_count: Cell<u32>,
    round_seconds: Cell<Option<f64>>,
    reset_round_seconds_on_next_observation: Cell<bool>,
    rounds_since_plain_token_timed: Cell<u32>,
    most_tokens_a_round: Cell<Option<f64>>,
    tokens_a_round_sample_count: Cell<u32>,
    replies_since_rounds_were_tried: Cell<u32>,
    last_writing_reply_expert_cache_capacity_bytes: Cell<Option<u64>>,
}

impl DraftRoundCosts {
    pub fn record_plain_token(&self, elapsed: Duration) {
        record(&self.plain_token_seconds, elapsed);
        if !elapsed.is_zero() {
            self.plain_token_sample_count
                .set(self.plain_token_sample_count.get().saturating_add(1));
            self.rounds_since_plain_token_timed.set(0);
        }
    }

    /// Number of directly timed non-zero plain-token steps recorded so far.
    #[must_use]
    pub fn plain_token_sample_count(&self) -> u32 {
        self.plain_token_sample_count.get()
    }

    /// True when drafting has run long enough since the last directly timed
    /// plain token that context growth may have shifted true plain-token cost.
    #[must_use]
    pub fn plain_token_timing_is_stale(&self) -> bool {
        self.rounds_since_plain_token_timed.get() >= PLAIN_TOKEN_STALE_ROUND_COUNT
    }

    /// Seeds the plain-token baseline from a load/warmup measurement so the
    /// first user reply already has a break-even figure without pausing rounds
    /// to time plain tokens, while keeping `plain_token_sample_count` below
    /// `MINIMUM_PLAIN_TOKEN_SAMPLES_FOR_LOCKOUT`.
    pub fn seed_warmup_plain_token(&self, elapsed: Duration) {
        if elapsed.is_zero() || self.plain_token_seconds.get().is_some() {
            return;
        }
        self.plain_token_seconds.set(Some(elapsed.as_secs_f64()));
    }

    /// Lowers an unconfirmed warmup seed if `DraftPolicy` self-healed its
    /// `T = 1` scale downward after cold load-time expert fetches settled.
    pub fn refine_warmup_plain_token_seconds(&self, refined_seconds: f64) {
        if self.plain_token_sample_count.get() > 0
            || !refined_seconds.is_finite()
            || refined_seconds <= 0.0
        {
            return;
        }
        if let Some(current) = self.plain_token_seconds.get()
            && refined_seconds < current
        {
            self.plain_token_seconds.set(Some(refined_seconds));
        }
    }

    pub fn record_round(&self, elapsed: Duration) {
        if !elapsed.is_zero() && self.reset_round_seconds_on_next_observation.replace(false) {
            self.round_seconds.set(Some(elapsed.as_secs_f64()));
        } else {
            record(&self.round_seconds, elapsed);
        }
        if !elapsed.is_zero() {
            self.rounds_since_plain_token_timed
                .set(self.rounds_since_plain_token_timed.get().saturating_add(1));
        }
    }

    /// Records what one count of rounds decided, a round.
    pub fn record_tokens_a_round(&self, tokens_a_round: f64) {
        let most_so_far = self.most_tokens_a_round.get().unwrap_or(0.0);
        self.most_tokens_a_round
            .set(Some(most_so_far.max(tokens_a_round)));
        self.tokens_a_round_sample_count
            .set(self.tokens_a_round_sample_count.get().saturating_add(1));
    }

    /// Whether a new reply should try rounds. It should not when the
    /// break-even is beyond anything rounds have decided on this model:
    /// a dense 27B's tree pass in MLX's layout costs four tokens' time
    /// where its rounds keep two and a half, and trying sixteen rounds a
    /// reply to learn that again cost each reply about two seconds. Such a
    /// model still tries once every few replies.
    pub fn should_a_reply_try_rounds(&self) -> bool {
        if self.plain_token_sample_count.get() < MINIMUM_PLAIN_TOKEN_SAMPLES_FOR_LOCKOUT
            || self.tokens_a_round_sample_count.get() < MINIMUM_ROUND_COUNTS_FOR_LOCKOUT
        {
            return true;
        }
        let (Some(break_even), Some(most_tokens_a_round)) = (
            self.break_even_tokens_a_round(),
            self.most_tokens_a_round.get(),
        ) else {
            return true;
        };
        if most_tokens_a_round * BREAK_EVEN_TOLERANCE >= break_even {
            return true;
        }
        let replies_since_a_try = self.replies_since_rounds_were_tried.get() + 1;
        let tries_again = replies_since_a_try >= REPLIES_BETWEEN_NEW_TRIES;
        self.replies_since_rounds_were_tried
            .set(if tries_again { 0 } else { replies_since_a_try });
        // Without this line a reply that never drafts leaves no trace of
        // why; it fires once a reply, so it costs nothing to keep.
        tracing::info!(
            break_even_tokens_a_round = break_even,
            most_tokens_a_round,
            round_milliseconds = ?self.round_milliseconds(),
            plain_token_milliseconds = ?self.plain_token_milliseconds(),
            tries_again,
            "draft rounds have not paid on this model as it serves now"
        );
        if tries_again {
            // Re-seed round latency on the retry reply's first real round so it
            // measures current hardware speed cleanly instead of blending into
            // stale pre-lockout residue, without breaking retry cadence if the
            // retry reply ends before running a round (#3441).
            self.reset_round_seconds_on_next_observation.set(true);
        }
        tries_again
    }

    /// The smoothed time of a draft round, once one was timed.
    pub fn round_milliseconds(&self) -> Option<f64> {
        self.round_seconds.get().map(seconds_as_milliseconds)
    }

    /// The smoothed time of a plain reply token, once one was timed.
    pub fn plain_token_milliseconds(&self) -> Option<f64> {
        self.plain_token_seconds.get().map(seconds_as_milliseconds)
    }

    /// Records the `astro_expert_cache` capacity active while writing a reply
    /// and resets both smoothed timings if residency shifted materially so
    /// break-even compares like with like. Returns `true` when reset.
    pub fn note_writing_reply_expert_cache_capacity(&self, capacity_bytes: u64) -> bool {
        let Some(previous_capacity_bytes) =
            self.last_writing_reply_expert_cache_capacity_bytes.get()
        else {
            self.last_writing_reply_expert_cache_capacity_bytes
                .set(Some(capacity_bytes));
            return false;
        };
        if !should_reset_for_expert_cache_capacity_change(previous_capacity_bytes, capacity_bytes) {
            return false;
        }
        self.reset();
        self.last_writing_reply_expert_cache_capacity_bytes
            .set(Some(capacity_bytes));
        true
    }

    /// Clears all smoothed timing and acceptance history after a live MLX
    /// memory-ceiling change, because moving between memory limits alters
    /// `astro_expert_cache` residency and therefore both plain-token and
    /// speculative-round latency.
    pub fn reset(&self) {
        self.plain_token_seconds.set(None);
        self.plain_token_sample_count.set(0);
        self.round_seconds.set(None);
        self.reset_round_seconds_on_next_observation.set(false);
        self.rounds_since_plain_token_timed.set(0);
        self.most_tokens_a_round.set(None);
        self.tokens_a_round_sample_count.set(0);
        self.replies_since_rounds_were_tried.set(0);
        self.last_writing_reply_expert_cache_capacity_bytes
            .set(None);
    }

    /// How many reply tokens a round must decide to cost what plain tokens
    /// cost; `None` until both a plain token and a round were timed.
    pub fn break_even_tokens_a_round(&self) -> Option<f64> {
        let plain_token_seconds = self.plain_token_seconds.get()?;
        let round_seconds = self.round_seconds.get()?;
        (plain_token_seconds > 0.0).then_some(round_seconds / plain_token_seconds)
    }
}

fn seconds_as_milliseconds(seconds: f64) -> f64 {
    seconds * 1_000.0
}

fn record(smoothed_seconds: &Cell<Option<f64>>, elapsed: Duration) {
    let step_seconds = elapsed.as_secs_f64();
    smoothed_seconds.set(Some(match smoothed_seconds.get() {
        Some(earlier_seconds) if earlier_seconds > 0.0 && step_seconds > 0.0 => {
            let bounded_seconds = step_seconds.min(earlier_seconds * MAXIMUM_UPWARD_STEP_RATIO);
            let weight = if bounded_seconds < earlier_seconds * FAST_DOWNWARD_RECOVERY_RATIO {
                FAST_DOWNWARD_RECOVERY_WEIGHT
            } else {
                NEW_STEP_WEIGHT
            };
            earlier_seconds + weight * (bounded_seconds - earlier_seconds)
        }
        Some(earlier_seconds) => {
            earlier_seconds + NEW_STEP_WEIGHT * (step_seconds - earlier_seconds)
        }
        None => step_seconds,
    }));
}

#[cfg(test)]
#[path = "draft_round_costs_tests.rs"]
mod tests;
