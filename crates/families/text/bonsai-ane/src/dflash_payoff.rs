//! Adaptive wall-clock payoff guard for pure-ANE DFlash2 speculative decoding.
//!
//! Compares rolling tokens-kept-per-round against the measured break-even ratio
//! (`round_ms / plain_token_ms`), entering exponential-backoff plain-decode
//! cooldown (`24 -> 48 -> 96 -> 128` tokens) on high-entropy prose where drafting
//! does not beat plain `reply_1`, and skipping tap copies until the final
//! warmup tail before re-probing.

use std::collections::VecDeque;

const PAYOFF_WINDOW_ROUNDS: usize = 4;
const ZERO_ACCEPT_STREAK_LIMIT: usize = 4;
const INITIAL_COOLDOWN_TOKENS: usize = 24;
const MAX_COOLDOWN_TOKENS: usize = 128;
const COOLDOWN_TAP_WARMUP_TOKENS: usize = 8;
const DEFAULT_BREAK_EVEN_KEPT: f64 = 1.75;
const MIN_BREAK_EVEN_KEPT: f64 = 1.25;
const MAX_BREAK_EVEN_KEPT: f64 = 3.50;
const TIMING_EWMA_ALPHA: f64 = 0.25;
/// Small margin so borderline workloads do not thrash in and out of cooldown.
const BREAK_EVEN_HYSTERESIS: f64 = 0.05;

/// Per-request adaptive payoff controller for pure-ANE DFlash2 speculation.
#[derive(Clone, Debug)]
pub(crate) struct AneSpeculationPayoff {
    recent_kept_counts: VecDeque<usize>,
    consecutive_zero_accept_rounds: usize,
    cooldown_remaining: usize,
    next_cooldown_tokens: usize,
    round_ms_ewma: Option<f64>,
    plain_token_ms_ewma: Option<f64>,
}

impl AneSpeculationPayoff {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            recent_kept_counts: VecDeque::with_capacity(PAYOFF_WINDOW_ROUNDS),
            consecutive_zero_accept_rounds: 0,
            cooldown_remaining: 0,
            next_cooldown_tokens: INITIAL_COOLDOWN_TOKENS,
            round_ms_ewma: None,
            plain_token_ms_ewma: None,
        }
    }

    #[must_use]
    pub(crate) fn is_cooling_down(&self) -> bool {
        self.cooldown_remaining > 0
    }

    /// Captures plain-step taps only during the final warmup window before
    /// re-probing so long cooldowns run at full native `reply_1` speed.
    #[must_use]
    pub(crate) fn should_record_plain_step_taps(&self) -> bool {
        self.cooldown_remaining <= COOLDOWN_TAP_WARMUP_TOKENS
    }

    #[must_use]
    pub(crate) fn break_even_kept_per_round(&self) -> f64 {
        match (self.round_ms_ewma, self.plain_token_ms_ewma) {
            (Some(round_ms), Some(plain_ms)) if plain_ms > 0.1 => {
                (round_ms / plain_ms).clamp(MIN_BREAK_EVEN_KEPT, MAX_BREAK_EVEN_KEPT)
            }
            _ => DEFAULT_BREAK_EVEN_KEPT,
        }
    }

    /// Records one completed speculative round (`accepted_draft_count` in
    /// `0..block_size`, elapsed milliseconds) and enters cooldown if rolling
    /// payoff falls below break-even.
    pub(crate) fn record_speculative_round(
        &mut self,
        accepted_draft_count: usize,
        round_elapsed_ms: f64,
    ) {
        update_ewma(&mut self.round_ms_ewma, round_elapsed_ms);
        let kept_tokens = accepted_draft_count + 1;
        if self.recent_kept_counts.len() == PAYOFF_WINDOW_ROUNDS {
            self.recent_kept_counts.pop_front();
        }
        self.recent_kept_counts.push_back(kept_tokens);

        if accepted_draft_count == 0 {
            self.consecutive_zero_accept_rounds += 1;
        } else {
            self.consecutive_zero_accept_rounds = 0;
        }
        if accepted_draft_count >= 2 {
            self.next_cooldown_tokens = INITIAL_COOLDOWN_TOKENS;
        }

        if self.should_enter_cooldown() {
            self.enter_cooldown();
        }
    }

    /// Records one plain `reply_1` fallback token and its wall-clock latency.
    pub(crate) fn record_plain_token(&mut self, plain_elapsed_ms: f64) {
        update_ewma(&mut self.plain_token_ms_ewma, plain_elapsed_ms);
        self.cooldown_remaining = self.cooldown_remaining.saturating_sub(1);
    }

    fn should_enter_cooldown(&self) -> bool {
        if self.consecutive_zero_accept_rounds >= ZERO_ACCEPT_STREAK_LIMIT {
            return true;
        }
        if self.recent_kept_counts.len() < PAYOFF_WINDOW_ROUNDS {
            return false;
        }
        let sum: usize = self.recent_kept_counts.iter().sum();
        let avg_kept = sum as f64 / self.recent_kept_counts.len() as f64;
        avg_kept + BREAK_EVEN_HYSTERESIS < self.break_even_kept_per_round()
    }

    fn enter_cooldown(&mut self) {
        self.cooldown_remaining = self.next_cooldown_tokens;
        self.next_cooldown_tokens = (self.next_cooldown_tokens * 2).min(MAX_COOLDOWN_TOKENS);
        self.recent_kept_counts.clear();
        self.consecutive_zero_accept_rounds = 0;
    }
}

fn update_ewma(slot: &mut Option<f64>, sample: f64) {
    if !sample.is_finite() || sample <= 0.0 {
        return;
    }
    *slot = Some(match *slot {
        Some(prev) => TIMING_EWMA_ALPHA * sample + (1.0 - TIMING_EWMA_ALPHA) * prev,
        None => sample,
    });
}

#[cfg(test)]
#[path = "dflash_payoff_tests.rs"]
mod tests;
