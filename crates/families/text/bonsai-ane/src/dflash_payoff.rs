//! Adaptive wall-clock payoff guard for pure-ANE DFlash2 speculative decoding.
//!
//! Compares 16-round decision windows against the measured break-even ratio
//! (`round_ms / plain_token_ms`, seeded from [`BonsaiAneExecutionPolicy`] when
//! no plain token has been timed yet), requiring two consecutive
//! below-break-even windows before entering exponential-backoff plain-decode
//! cooldown (`32 -> 64 -> 128` tokens, aligned with `DraftRoundPayoff`).
//! Because `COOLDOWN_TAP_WARMUP_TOKENS` matches `INITIAL_COOLDOWN_TOKENS` (`32`),
//! an initial cooldown captures every plain token's taps with zero position gap
//! so re-probing never resets `DFlashDrafterRunner`'s conversation KV state
//! (issue #3551).

const DECISION_WINDOW_ROUNDS: usize = 16;
const SHORT_WINDOWS_BEFORE_COOLDOWN: usize = 2;
const ZERO_ACCEPT_STREAK_LIMIT: usize = 6;
const INITIAL_COOLDOWN_TOKENS: usize = 32;
const MAX_COOLDOWN_TOKENS: usize = 128;
/// Matches `INITIAL_COOLDOWN_TOKENS` so the first short cooldown preserves
/// unbroken tap continuity and never triggers `DFlashDrafterRunner::reset`.
const COOLDOWN_TAP_WARMUP_TOKENS: usize = 32;
/// Real ANE `round_ms / plain_token_ms` sits around `1.46` on 9B (`114 ms / 78 ms`)
/// and `~1.52–1.55` on 2B/4B (`BonsaiAneExecutionPolicy` supplies the per-tier prior).
const DEFAULT_BREAK_EVEN_KEPT: f64 = 1.45;
const MIN_BREAK_EVEN_KEPT: f64 = 1.25;
const MAX_BREAK_EVEN_KEPT: f64 = 3.50;
const TIMING_EWMA_ALPHA: f64 = 0.25;
/// Small margin so borderline workloads do not thrash in and out of cooldown.
const BREAK_EVEN_HYSTERESIS: f64 = 0.05;

/// Per-request adaptive payoff controller for pure-ANE DFlash2 speculation.
#[derive(Clone, Debug)]
pub(crate) struct AneSpeculationPayoff {
    initial_break_even_kept: f64,
    window_rounds: usize,
    window_kept_tokens: usize,
    short_windows_in_a_row: usize,
    consecutive_cooldown_count: usize,
    consecutive_zero_accept_rounds: usize,
    cooldown_remaining: usize,
    next_cooldown_tokens: usize,
    round_ms_ewma: Option<f64>,
    plain_token_ms_ewma: Option<f64>,
}

impl AneSpeculationPayoff {
    #[cfg(test)]
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::with_initial_break_even(DEFAULT_BREAK_EVEN_KEPT)
    }

    #[must_use]
    pub(crate) fn with_initial_break_even(initial_break_even: f64) -> Self {
        let sanitized_initial = if initial_break_even.is_finite() {
            initial_break_even.clamp(MIN_BREAK_EVEN_KEPT, MAX_BREAK_EVEN_KEPT)
        } else {
            DEFAULT_BREAK_EVEN_KEPT
        };
        Self {
            initial_break_even_kept: sanitized_initial,
            window_rounds: 0,
            window_kept_tokens: 0,
            short_windows_in_a_row: 0,
            consecutive_cooldown_count: 0,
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

    /// Captures plain-step taps throughout an initial 32-token cooldown (and
    /// during the trailing 32-token warmup tail of backed-off 64/128-token
    /// cooldowns) so re-probing resumes with contiguous context.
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
            _ => self.initial_break_even_kept,
        }
    }

    /// Records one completed speculative round (`accepted_draft_count` in
    /// `0..block_size`, elapsed milliseconds) and enters cooldown only after
    /// sustained below-break-even payoff or a prolonged zero-accept streak.
    pub(crate) fn record_speculative_round(
        &mut self,
        accepted_draft_count: usize,
        round_elapsed_ms: f64,
    ) {
        update_ewma(&mut self.round_ms_ewma, round_elapsed_ms);
        let kept_tokens = accepted_draft_count + 1;
        self.window_rounds += 1;
        self.window_kept_tokens += kept_tokens;

        if accepted_draft_count == 0 {
            self.consecutive_zero_accept_rounds += 1;
        } else {
            self.consecutive_zero_accept_rounds = 0;
        }
        if accepted_draft_count >= 2 {
            self.next_cooldown_tokens = INITIAL_COOLDOWN_TOKENS;
        }

        if self.consecutive_zero_accept_rounds >= ZERO_ACCEPT_STREAK_LIMIT {
            self.enter_cooldown();
            return;
        }
        if self.window_rounds >= DECISION_WINDOW_ROUNDS {
            self.evaluate_completed_window();
        }
    }

    /// Records one plain `reply_1` fallback token and its wall-clock latency.
    pub(crate) fn record_plain_token(&mut self, plain_elapsed_ms: f64) {
        update_ewma(&mut self.plain_token_ms_ewma, plain_elapsed_ms);
        self.cooldown_remaining = self.cooldown_remaining.saturating_sub(1);
    }

    fn evaluate_completed_window(&mut self) {
        let average_kept = self.window_kept_tokens as f64 / self.window_rounds as f64;
        self.window_rounds = 0;
        self.window_kept_tokens = 0;

        if average_kept + BREAK_EVEN_HYSTERESIS >= self.break_even_kept_per_round() {
            self.short_windows_in_a_row = 0;
            self.consecutive_cooldown_count = 0;
            self.next_cooldown_tokens = INITIAL_COOLDOWN_TOKENS;
            return;
        }

        self.short_windows_in_a_row += 1;
        let required_short_windows = if self.consecutive_cooldown_count > 0 {
            1
        } else {
            SHORT_WINDOWS_BEFORE_COOLDOWN
        };
        if self.short_windows_in_a_row >= required_short_windows {
            self.enter_cooldown();
        }
    }

    fn enter_cooldown(&mut self) {
        self.cooldown_remaining = self.next_cooldown_tokens;
        self.next_cooldown_tokens = (self.next_cooldown_tokens * 2).min(MAX_COOLDOWN_TOKENS);
        self.consecutive_cooldown_count = self.consecutive_cooldown_count.saturating_add(1);
        self.window_rounds = 0;
        self.window_kept_tokens = 0;
        self.short_windows_in_a_row = 0;
        self.consecutive_zero_accept_rounds = 0;
    }
}

fn update_ewma(ewma_slot: &mut Option<f64>, latency_sample_ms: f64) {
    if !latency_sample_ms.is_finite() || latency_sample_ms <= 0.0 {
        return;
    }
    *ewma_slot = Some(match *ewma_slot {
        Some(previous_ms) => {
            TIMING_EWMA_ALPHA * latency_sample_ms + (1.0 - TIMING_EWMA_ALPHA) * previous_ms
        }
        None => latency_sample_ms,
    });
}

#[cfg(test)]
#[path = "dflash_payoff_tests.rs"]
mod tests;
