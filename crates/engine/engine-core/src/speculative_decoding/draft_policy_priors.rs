//! Prior curves, Beta reliability bins, and dense block widener supporting
//! `DraftPolicy`.

use super::draft_policy::{
    DENSE_COMPACT_BLOCK_ROWS, DENSE_WIDE_BLOCK_ROWS, DraftTargetCostProfile, DraftWidthDecision,
    MAXIMUM_POLICY_VERIFY_ROWS, RELIABILITY_BIN_COUNT,
};

pub(super) const COPY_BUCKET_COUNT: usize = 4;
const RELIABILITY_PRIOR_STRENGTH: f64 = 4.0;
const COPY_BUCKET_PRIOR_STRENGTH: f64 = 4.0;
const DENSE_WIDEN_KEPT_ROW_THRESHOLD: usize = 4;
const DENSE_NARROW_KEPT_ROW_THRESHOLD: usize = 3;
const DENSE_NARROW_LOW_ROUND_STREAK: u32 = 4;
const RATE_TIE_EPSILON: f64 = 1e-6;

#[derive(Debug, Clone, Copy)]
pub(super) struct BetaBin {
    alpha: f64,
    beta: f64,
}

impl BetaBin {
    pub(super) fn from_prior(mean: f64, strength: f64) -> Self {
        let clamped_mean = mean.clamp(0.05, 0.95);
        Self {
            alpha: strength * clamped_mean,
            beta: strength * (1.0 - clamped_mean),
        }
    }

    pub(super) fn mean(&self) -> f64 {
        let total = self.alpha + self.beta;
        if total <= 0.0 || !total.is_finite() {
            return 0.0;
        }
        (self.alpha / total).clamp(0.0, 1.0)
    }

    pub(super) fn observe(&mut self, was_accepted: bool, decay: f64) {
        self.alpha *= decay;
        self.beta *= decay;
        if was_accepted {
            self.alpha += 1.0;
        } else {
            self.beta += 1.0;
        }
    }
}

/// Adaptive dense DFlash2 block controller (`16 <-> 8` rows).
///
/// Starts at 16 rows (one full 16-row register-ordered matrix-unit tile on
/// dense targets, where 16 rows cost nearly the same as 8 while yielding
/// substantially higher branching acceptance), narrows to 8 rows only after
/// four consecutive low wide rounds keep `< 3` rows (`<= 1` kept draft), and
/// widens back to 16 immediately after a compact round keeps `>= 4` rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseBlockWidener {
    current_block_rows: usize,
    consecutive_low_wide_rounds: u32,
}

impl Default for DenseBlockWidener {
    fn default() -> Self {
        Self::new()
    }
}

impl DenseBlockWidener {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            current_block_rows: DENSE_WIDE_BLOCK_ROWS,
            consecutive_low_wide_rounds: 0,
        }
    }

    #[must_use]
    pub const fn current_block_rows(&self) -> usize {
        self.current_block_rows
    }

    /// Updates block width from a completed round that kept `kept_row_count`
    /// rows (anchor included) out of `verified_row_count`.
    pub fn observe_round(&mut self, kept_row_count: usize, verified_row_count: usize) {
        if self.current_block_rows < DENSE_WIDE_BLOCK_ROWS {
            if verified_row_count > 1 && kept_row_count >= DENSE_WIDEN_KEPT_ROW_THRESHOLD {
                self.current_block_rows = DENSE_WIDE_BLOCK_ROWS;
                self.consecutive_low_wide_rounds = 0;
            }
            return;
        }
        if verified_row_count > 1 && kept_row_count >= DENSE_NARROW_KEPT_ROW_THRESHOLD {
            self.consecutive_low_wide_rounds = 0;
        } else {
            self.consecutive_low_wide_rounds = self.consecutive_low_wide_rounds.saturating_add(1);
            if self.consecutive_low_wide_rounds >= DENSE_NARROW_LOW_ROUND_STREAK {
                self.current_block_rows = DENSE_COMPACT_BLOCK_ROWS;
                self.consecutive_low_wide_rounds = 0;
            }
        }
    }

    pub fn reset(&mut self) {
        self.current_block_rows = DENSE_WIDE_BLOCK_ROWS;
        self.consecutive_low_wide_rounds = 0;
    }
}

pub(super) fn default_neural_tokens_for_profile(profile: DraftTargetCostProfile) -> f64 {
    match profile {
        DraftTargetCostProfile::Dense => 2.8,
        DraftTargetCostProfile::SparseMoeResident => 1.8,
        DraftTargetCostProfile::SparseMoeStreamed => 1.3,
    }
}

pub(super) fn prior_relative_cost_curve(
    profile: DraftTargetCostProfile,
) -> [f64; MAXIMUM_POLICY_VERIFY_ROWS + 1] {
    let mut relative = [1.0f64; MAXIMUM_POLICY_VERIFY_ROWS + 1];
    match profile {
        DraftTargetCostProfile::Dense => {
            // Measured Dense 27B verify scaling: 1 row ~65 ms -> 16 rows ~69 ms (~1.06x).
            for (rows, entry) in relative.iter_mut().enumerate().skip(2) {
                *entry = 1.0 + 0.005 * (rows - 1) as f64;
            }
        }
        DraftTargetCostProfile::SparseMoeResident => {
            // Measured total round cost (draft + verify + keep) relative to T=1
            // plain decode on resident Qwen4-35B-A3B via `qwen4-dflash2-payoff`
            // (`14.24 ms` at T=1 -> `22.63 ms` at T=4 -> `27.72 ms` at T=6 ->
            // `32.08 ms` at T=8: `b(4)=1.59`, `b(6)=1.95`, `b(8)=2.25`).
            // `b(2)` and `b(3)` include the fixed ~3 ms drafter step jump at
            // `T >= 2` (`+0.21` of `T=1`) plus per-row MoE verify slope so
            // observing `T = 2` never inflates `b(4)` via `reconcile_other_widths`
            // and starves 4-row prose trees (#3441).
            let measured_low: [f64; 9] = [1.0, 1.0, 1.38, 1.49, 1.59, 1.77, 1.95, 2.10, 2.25];
            relative[..9].copy_from_slice(&measured_low);
            for (rows, entry) in relative.iter_mut().enumerate().skip(9) {
                *entry = 2.25 + 0.15 * (rows - 8) as f64;
            }
        }
        DraftTargetCostProfile::SparseMoeStreamed => {
            // Include the fixed drafter step jump at T=2 before linear streamed
            // verify scaling so T=2 does not appear artificially cheaper than T=4.
            relative[2] = 1.34;
            for (rows, entry) in relative.iter_mut().enumerate().skip(3) {
                *entry = 1.0 + 0.25 * (rows - 1) as f64;
            }
        }
    }
    relative
}

pub(super) fn initial_reliability_bins() -> [BetaBin; RELIABILITY_BIN_COUNT] {
    std::array::from_fn(|bin_index| {
        let midpoint = (bin_index as f64 + 0.5) / RELIABILITY_BIN_COUNT as f64;
        BetaBin::from_prior(midpoint, RELIABILITY_PRIOR_STRENGTH)
    })
}

pub(super) fn initial_copy_buckets() -> [BetaBin; COPY_BUCKET_COUNT] {
    // Priors across match lengths `<6`, `6..12`, `12..24`, `>=24`.
    // Verified 12..24 (including edit-realigned continuations) and >=24
    // verbatim runs must start high enough to probe against a fast DFlash2
    // neural rate instead of being locked out before observing real copy hits;
    // `COPY_BUCKET_PRIOR_STRENGTH = 4.0` still decays rapidly on misses (#3448).
    let prior_means = [0.25, 0.55, 0.94, 0.95];
    std::array::from_fn(|bucket_index| {
        BetaBin::from_prior(prior_means[bucket_index], COPY_BUCKET_PRIOR_STRENGTH)
    })
}

pub(super) fn reliability_bin_index(raw_confidence: f32) -> Option<usize> {
    if !raw_confidence.is_finite() {
        return None;
    }
    let clamped = f64::from(raw_confidence).clamp(0.0, 1.0);
    let scaled = (clamped * RELIABILITY_BIN_COUNT as f64).floor() as usize;
    Some(scaled.min(RELIABILITY_BIN_COUNT - 1))
}

pub(super) fn copy_bucket_index(match_length: usize) -> usize {
    if match_length < 6 {
        0
    } else if match_length < 12 {
        1
    } else if match_length < 24 {
        2
    } else {
        3
    }
}

pub(super) fn geometric_expected_tokens(step_accept: f64, proposed_tokens: usize) -> f64 {
    let clamped_accept = step_accept.clamp(0.0, 1.0);
    let mut expected = 1.0;
    let mut reach = 1.0;
    for _ in 0..proposed_tokens {
        reach *= clamped_accept;
        expected += reach;
    }
    expected
}

pub(super) fn beats_current_decision(
    candidate_rate: f64,
    candidate_rows: usize,
    current_best: &DraftWidthDecision,
) -> bool {
    if candidate_rate > current_best.expected_tokens_per_ms + RATE_TIE_EPSILON {
        return true;
    }
    (candidate_rate - current_best.expected_tokens_per_ms).abs() <= RATE_TIE_EPSILON
        && candidate_rows < current_best.verify_row_count
}

pub(super) fn ema(previous: f64, observation: f64, alpha: f64) -> f64 {
    previous + alpha * (observation - previous)
}

/// Winsorizes a single latency observation around its previous EMA (or initial
/// ceiling on the first sample) so cold Metal shader compiles or OS stalls do
/// not poison `context_copy` verify-only or neural drafter latency estimates.
pub(super) fn winsorized_ema_latency(
    previous_ms: Option<f64>,
    observed_ms: f64,
    initial_ceiling_ms: f64,
    alpha: f64,
) -> f64 {
    match previous_ms {
        Some(existing_ms) => {
            let clamped = observed_ms.clamp(existing_ms * 0.75, existing_ms * 1.25);
            ema(existing_ms, clamped, alpha)
        }
        None => observed_ms.min(initial_ceiling_ms.max(observed_ms.min(1e-6))),
    }
}
