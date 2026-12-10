//! Content-adaptive multi-token-prediction depth controller with auto-parking.
//!
//! Adapted from oMLX's `BatchPolicy` (`omlx/patches/mlx_lm_mtp/batch_policy.py`,
//! Apache-2.0): tracks per-depth median round latency and per-position
//! conditional acceptance probability (EMA), computes each depth's expected
//! throughput `score(d) = expected_tokens(d) / median_round_ms(d)`, switches
//! depth with 3% hysteresis, periodically probes stale depths, and auto-parks
//! to ordinary 1-token decode with exponential cooldown backoff when ordinary
//! decode beats the best MTP depth.

use std::collections::VecDeque;

use crate::qwen3_5_text::model::reply_stage_tally::MtpDepthLatencySeed;

const COST_WINDOW_SIZE: usize = 8;
const CALIBRATION_SAMPLES_PER_DEPTH: usize = 3;
const ORDINARY_BASELINE_SAMPLES: usize = 3;
const INITIAL_ACCEPTANCE_PRIOR: f64 = 0.80;
const MINIMUM_EMA_WEIGHT: f64 = 0.08;
const SWITCH_HYSTERESIS_FACTOR: f64 = 1.03;
const CLEAR_LOSS_FRACTION: f64 = 0.85;
const CLEAR_LOSS_PARK_STREAK: u32 = 4;
const MARGINAL_LOSS_PARK_STREAK: u32 = 16;
const PROBE_INTERVAL_MILLISECONDS: f64 = 1_500.0;
const STALE_DEPTH_MILLISECONDS: f64 = 3_000.0;
const CLOSE_RIVAL_FACTOR: f64 = 1.25;
const INITIAL_PARK_COOLDOWN_STEPS: u32 = 128;
const MAXIMUM_PARK_COOLDOWN_STEPS: u32 = 4_096;
const MINIMUM_DURATION_MILLISECONDS: f64 = 1e-3;

/// Chooses how many draft tokens each MTP round should propose and whether MTP
/// should park temporarily in favour of ordinary 1-token decode.
#[derive(Debug)]
pub(in crate::qwen3_5_text) struct AdaptiveMtpDepthController {
    max_depth: usize,
    current_depth: usize,
    is_fixed: bool,
    ordinary_step_durations_ms: VecDeque<f64>,
    per_depth_durations_ms: Vec<VecDeque<f64>>,
    per_position_acceptance: Vec<f64>,
    per_position_reached_count: Vec<u64>,
    per_depth_last_seen_ms: Vec<f64>,
    elapsed_mtp_ms: f64,
    last_probe_ms: f64,
    losing_streak: u32,
    clear_losing_streak: u32,
    next_park_cooldown_steps: u32,
    remaining_parked_steps: u32,
}

impl AdaptiveMtpDepthController {
    /// Fixed depth controller used when the caller explicitly configured a
    /// draft count: no calibration search, no depth switching, and no parking.
    #[must_use]
    pub(in crate::qwen3_5_text) fn fixed(depth: usize) -> Self {
        let clamped_depth = depth.max(1);
        Self::new(clamped_depth, clamped_depth, true)
    }

    /// Adaptive controller searching depths `1..=max_depth`, starting from
    /// `initial_depth` so short replies immediately use the empirically strong
    /// default while longer replies settle on the fastest depth for the content.
    #[must_use]
    pub(in crate::qwen3_5_text) fn adaptive(initial_depth: usize, max_depth: usize) -> Self {
        let clamped_max = max_depth.max(1);
        let clamped_initial = initial_depth.clamp(1, clamped_max);
        Self::new(clamped_initial, clamped_max, false)
    }

    fn new(initial_depth: usize, max_depth: usize, is_fixed: bool) -> Self {
        Self {
            max_depth,
            current_depth: initial_depth,
            is_fixed,
            ordinary_step_durations_ms: VecDeque::with_capacity(COST_WINDOW_SIZE),
            per_depth_durations_ms: vec![VecDeque::with_capacity(COST_WINDOW_SIZE); max_depth],
            per_position_acceptance: vec![INITIAL_ACCEPTANCE_PRIOR; max_depth],
            per_position_reached_count: vec![0; max_depth],
            per_depth_last_seen_ms: vec![0.0; max_depth],
            elapsed_mtp_ms: 0.0,
            last_probe_ms: 0.0,
            losing_streak: 0,
            clear_losing_streak: 0,
            next_park_cooldown_steps: INITIAL_PARK_COOLDOWN_STEPS,
            remaining_parked_steps: 0,
        }
    }

    /// The draft depth the next MTP round should use (`1..=max_depth`).
    #[must_use]
    pub(in crate::qwen3_5_text) const fn current_depth(&self) -> usize {
        self.current_depth
    }

    /// Seeds per-depth and ordinary-decode latency windows from a prior reply on
    /// the same loaded model so this reply skips cold calibration while keeping
    /// content-dependent acceptance probabilities fresh.
    pub(in crate::qwen3_5_text) fn apply_latency_seed(&mut self, seed: &MtpDepthLatencySeed) {
        if self.is_fixed || seed.per_depth_durations_ms.len() != self.max_depth {
            return;
        }
        self.ordinary_step_durations_ms.clear();
        for &duration_ms in &seed.ordinary_step_durations_ms {
            push_bounded(
                &mut self.ordinary_step_durations_ms,
                duration_ms.max(MINIMUM_DURATION_MILLISECONDS),
            );
        }
        for (depth_index, durations) in seed.per_depth_durations_ms.iter().enumerate() {
            self.per_depth_durations_ms[depth_index].clear();
            for &duration_ms in durations {
                push_bounded(
                    &mut self.per_depth_durations_ms[depth_index],
                    duration_ms.max(MINIMUM_DURATION_MILLISECONDS),
                );
            }
        }
        if seed.preferred_depth >= 1 {
            self.current_depth = seed.preferred_depth.clamp(1, self.max_depth);
        }
    }

    /// Exports calibrated latency windows for seeding subsequent replies on the
    /// same loaded model, or `None` while fixed or still calibrating.
    #[must_use]
    pub(in crate::qwen3_5_text) fn export_latency_seed(&self) -> Option<MtpDepthLatencySeed> {
        if self.is_fixed || self.next_uncalibrated_depth().is_some() {
            return None;
        }
        Some(MtpDepthLatencySeed {
            ordinary_step_durations_ms: self.ordinary_step_durations_ms.iter().copied().collect(),
            per_depth_durations_ms: self
                .per_depth_durations_ms
                .iter()
                .map(|durations| durations.iter().copied().collect())
                .collect(),
            preferred_depth: self.current_depth,
        })
    }

    /// True while MTP has parked to run ordinary 1-token decode during cooldown.
    #[must_use]
    pub(in crate::qwen3_5_text) const fn is_parked(&self) -> bool {
        !self.is_fixed && self.remaining_parked_steps > 0
    }

    /// True once MTP depth calibration has finished and `score(0)` still needs
    /// steady-state ordinary-decode samples so a slow post-prefill initial step
    /// does not skew the baseline and delay auto-parking.
    #[must_use]
    pub(in crate::qwen3_5_text) fn should_refresh_ordinary_baseline(&self) -> bool {
        !self.is_fixed
            && !self.is_parked()
            && self.ordinary_step_durations_ms.len() < ORDINARY_BASELINE_SAMPLES
            && self.next_uncalibrated_depth().is_none()
    }

    /// Records one measured ordinary 1-token decode duration and advances any
    /// active parking cooldown.
    pub(in crate::qwen3_5_text) fn observe_ordinary_step(&mut self, duration_milliseconds: f64) {
        push_bounded(
            &mut self.ordinary_step_durations_ms,
            duration_milliseconds.max(MINIMUM_DURATION_MILLISECONDS),
        );
        if self.remaining_parked_steps == 0 {
            return;
        }
        self.remaining_parked_steps -= 1;
        if self.remaining_parked_steps == 0 {
            self.reset_after_park_cooldown();
        }
    }

    /// Records one completed MTP round's acceptance and round latency, then
    /// updates `current_depth` or parks if ordinary decode consistently wins.
    pub(in crate::qwen3_5_text) fn observe_mtp_round(
        &mut self,
        depth: usize,
        accepted_draft_count: usize,
        duration_milliseconds: f64,
    ) {
        if depth == 0 || depth > self.max_depth {
            return;
        }
        self.update_acceptance_estimates(depth, accepted_draft_count);
        if self.is_fixed {
            return;
        }
        let clamped_milliseconds = duration_milliseconds.max(MINIMUM_DURATION_MILLISECONDS);
        self.elapsed_mtp_ms += clamped_milliseconds;
        // Astronomical's verify forward is synchronous per round, so a depth
        // switch or single-round staleness probe has no async prior-depth head
        // in flight and can record its timing sample immediately.
        let depth_index = depth - 1;
        push_bounded(
            &mut self.per_depth_durations_ms[depth_index],
            clamped_milliseconds,
        );
        self.per_depth_last_seen_ms[depth_index] = self.elapsed_mtp_ms;
        if let Some(uncalibrated_depth) = self.next_uncalibrated_depth() {
            self.current_depth = uncalibrated_depth;
            return;
        }
        self.select_best_depth_and_check_parking();
    }

    /// Expected tokens per millisecond at `depth` (`0` = ordinary decode).
    #[must_use]
    pub(in crate::qwen3_5_text) fn score(&self, depth: usize) -> f64 {
        if depth == 0 {
            return median_of(&self.ordinary_step_durations_ms)
                .map_or(0.0, |median_ms| 1.0 / median_ms);
        }
        let Some(durations) = self.per_depth_durations_ms.get(depth - 1) else {
            return 0.0;
        };
        let Some(median_ms) = median_of(durations) else {
            return 0.0;
        };
        let mut expected_tokens = 1.0;
        let mut prefix_reach = 1.0;
        for acceptance_probability in &self.per_position_acceptance[..depth] {
            prefix_reach *= *acceptance_probability;
            expected_tokens += prefix_reach;
        }
        expected_tokens / median_ms
    }

    /// True once losing streaks justify parking MTP in favour of ordinary decode.
    #[must_use]
    pub(in crate::qwen3_5_text) const fn should_park(&self) -> bool {
        !self.is_fixed
            && (self.losing_streak >= MARGINAL_LOSS_PARK_STREAK
                || self.clear_losing_streak >= CLEAR_LOSS_PARK_STREAK)
    }

    /// Enters parked mode for the current cooldown and doubles the next cooldown
    /// up to `MAXIMUM_PARK_COOLDOWN_STEPS`.
    pub(in crate::qwen3_5_text) fn park(&mut self) {
        if self.is_fixed {
            return;
        }
        self.remaining_parked_steps = self.next_park_cooldown_steps;
        self.next_park_cooldown_steps =
            (self.next_park_cooldown_steps * 2).min(MAXIMUM_PARK_COOLDOWN_STEPS);
        self.losing_streak = 0;
        self.clear_losing_streak = 0;
    }

    fn update_acceptance_estimates(&mut self, depth: usize, accepted_draft_count: usize) {
        for position in 0..depth {
            if accepted_draft_count < position {
                break;
            }
            let accepted_at_position = if accepted_draft_count > position {
                1.0
            } else {
                0.0
            };
            self.per_position_reached_count[position] += 1;
            let weight = MINIMUM_EMA_WEIGHT
                .max(1.0 / (self.per_position_reached_count[position] as f64 + 1.0));
            let estimate = &mut self.per_position_acceptance[position];
            *estimate += weight * (accepted_at_position - *estimate);
        }
    }

    fn next_uncalibrated_depth(&self) -> Option<usize> {
        // Finish calibrating the current depth first so we don't thrash on the
        // stability gate, then sweep remaining depths from highest to lowest.
        if self.per_depth_durations_ms[self.current_depth - 1].len() < CALIBRATION_SAMPLES_PER_DEPTH
        {
            return Some(self.current_depth);
        }
        (1..=self.max_depth).rev().find(|&depth| {
            self.per_depth_durations_ms[depth - 1].len() < CALIBRATION_SAMPLES_PER_DEPTH
        })
    }

    fn select_best_depth_and_check_parking(&mut self) {
        let mut best_depth = 1;
        let mut best_score = self.score(1);
        for candidate_depth in 2..=self.max_depth {
            let candidate_score = self.score(candidate_depth);
            if candidate_score > best_score {
                best_depth = candidate_depth;
                best_score = candidate_score;
            }
        }
        if best_score > self.score(self.current_depth) * SWITCH_HYSTERESIS_FACTOR {
            self.current_depth = best_depth;
        }
        let ordinary_score = self.score(0);
        if ordinary_score > 0.0 {
            self.losing_streak = if best_score <= ordinary_score * SWITCH_HYSTERESIS_FACTOR {
                self.losing_streak + 1
            } else {
                0
            };
            self.clear_losing_streak = if best_score < ordinary_score * CLEAR_LOSS_FRACTION {
                self.clear_losing_streak + 1
            } else {
                0
            };
        }
        self.maybe_probe_stale_depth(best_score);
    }

    fn maybe_probe_stale_depth(&mut self, best_score: f64) {
        if self.max_depth <= 1
            || self.elapsed_mtp_ms - self.last_probe_ms < PROBE_INTERVAL_MILLISECONDS
        {
            return;
        }
        let mut stalest_depth = 1;
        let mut oldest_seen_milliseconds = self.per_depth_last_seen_ms[0];
        for depth in 2..=self.max_depth {
            let seen_milliseconds = self.per_depth_last_seen_ms[depth - 1];
            if seen_milliseconds < oldest_seen_milliseconds {
                oldest_seen_milliseconds = seen_milliseconds;
                stalest_depth = depth;
            }
        }
        let stale_age_milliseconds = self.elapsed_mtp_ms - oldest_seen_milliseconds;
        if stalest_depth != self.current_depth
            && (self.score(stalest_depth) * CLOSE_RIVAL_FACTOR >= best_score
                || stale_age_milliseconds >= STALE_DEPTH_MILLISECONDS)
        {
            self.current_depth = stalest_depth;
            self.last_probe_ms = self.elapsed_mtp_ms;
        }
    }

    fn reset_after_park_cooldown(&mut self) {
        for durations in &mut self.per_depth_durations_ms {
            durations.clear();
        }
        self.per_depth_last_seen_ms.fill(0.0);
        self.per_position_acceptance.fill(INITIAL_ACCEPTANCE_PRIOR);
        self.per_position_reached_count.fill(0);
        self.current_depth = self.max_depth.clamp(1, 2);
        self.losing_streak = 0;
        self.clear_losing_streak = 0;
    }
}

fn push_bounded(window: &mut VecDeque<f64>, sample: f64) {
    if window.len() == COST_WINDOW_SIZE {
        window.pop_front();
    }
    window.push_back(sample);
}

fn median_of(window: &VecDeque<f64>) -> Option<f64> {
    if window.is_empty() {
        return None;
    }
    let mut sorted: Vec<f64> = window.iter().copied().collect();
    sorted.sort_by(f64::total_cmp);
    let middle_index = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        Some(sorted[middle_index])
    } else {
        Some(0.5 * (sorted[middle_index - 1] + sorted[middle_index]))
    }
}

#[cfg(test)]
#[path = "adaptive_mtp_depth_tests.rs"]
mod adaptive_mtp_depth_tests;
