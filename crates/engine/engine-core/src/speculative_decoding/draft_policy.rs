//! Online throughput-maximizing speculative drafting policy (`DraftPolicy`).
//!
//! Governs DFlash2, MTP, and `context_copy` speculative rounds with one shared,
//! model-agnostic controller that chooses verify width
//! `T* = argmax_T E[accepted(T)] / cost_ms(T)`:
//!
//! - **Calibrated acceptance (Beta reliability bins):** maps raw per-step
//!   drafter/selector confidences through 16 exponentially-decayed Beta bins so
//!   overconfident tail steps are truncated before inflating verify cost.
//! - **Factored latency model (`cost_ms(T) = s * b(T)`):** separates fast
//!   global scale drift `s` (context growth, `astro_expert_cache` pressure)
//!   from relative per-width cost shape `b(T)` (with `b(1) = 1.0`), seeded at
//!   load/warmup without sacrificing the user's first reply, and falling back
//!   to plain decode (`T* = 1`) whenever no `T > 1` beats `1 / cost_ms(1)`.
//! - **Memory-headroom bound:** caps maximum candidate `T` from `MemoryLedger`
//!   headroom and per-extra-row working-set cost so speculative verification
//!   never triggers `ActiveMemoryLimitExceeded`.
//! - **Adaptive dense DFlash2 block narrowing (`16 <-> 8`):** starts at the
//!   full 16-row (15-node) tree so register-ordered dense targets get full
//!   branching acceptance in one 16-row matrix-unit tile, narrows to 8 rows
//!   only after four consecutive low wide rounds (`< 3` rows kept, i.e. `<= 1`
//!   draft kept), and widens immediately back to 16 when a compact round keeps
//!   `>= 4` rows.
//! - **Calibrated `context_copy` arbitration:** tracks empirical acceptance
//!   across 4 match-length buckets (`<6`, `6..12`, `12..24`, `>=24`) and
//!   overrides the neural drafter only when copy token rate exceeds the neural
//!   rate by `CONTEXT_COPY_SAFETY_MARGIN` (`1.03x`).

/// Maximum verification width tracked by the factored latency table.
pub const MAXIMUM_POLICY_VERIFY_ROWS: usize = 16;

/// Number of equal-width empirical reliability bins covering `[0.0, 1.0]`.
pub const RELIABILITY_BIN_COUNT: usize = 16;

/// Default compact DFlash2 drafter block size on dense targets.
pub const DENSE_COMPACT_BLOCK_ROWS: usize = 8;

/// Wide DFlash2 drafter block size on dense targets during high acceptance.
pub const DENSE_WIDE_BLOCK_ROWS: usize = 16;

/// Required rate advantage before `context_copy` preempts a neural drafter.
pub const CONTEXT_COPY_SAFETY_MARGIN: f64 = 1.03;

const RELIABILITY_PRIOR_STRENGTH: f64 = 4.0;
const RELIABILITY_DECAY: f64 = 0.985;
const GLOBAL_SCALE_DIRECT_ALPHA: f64 = 0.15;
const GLOBAL_SCALE_DRIFT_ALPHA: f64 = 0.05;
const RELATIVE_SHAPE_ALPHA: f64 = 0.10;
const NEURAL_RATE_EMA_ALPHA: f64 = 0.15;
const DEFAULT_UNSEEDED_STEP_MS: f64 = 15.0;
const MINIMUM_RELATIVE_COST: f64 = 1.0;
const MAXIMUM_RELATIVE_COST: f64 = 16.0;
const RATE_TIE_EPSILON: f64 = 1e-6;
const COPY_BUCKET_COUNT: usize = 4;
const COPY_BUCKET_PRIOR_STRENGTH: f64 = 4.0;
const COPY_BUCKET_DECAY: f64 = 0.98;
const DENSE_WIDEN_KEPT_ROW_THRESHOLD: usize = 4;
const DENSE_NARROW_KEPT_ROW_THRESHOLD: usize = 3;
const DENSE_NARROW_LOW_ROUND_STREAK: u32 = 4;

/// Target memory/compute shape used to initialize the prior relative cost curve
/// `b(T)` before empirical round timings refine each width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftTargetCostProfile {
    /// Dense target: reads every weight once per forward so extra rows cost
    /// very little beyond attention and MLP activation bandwidth.
    Dense,
    /// Resident sparse MoE target: extra rows widen the per-layer routed
    /// expert union (`1.0x -> ~2.15x` across `1..=8` rows on 35B-A3B).
    SparseMoeResident,
    /// Streamed sparse MoE target: extra rows incur steeper `astro_expert_cache`
    /// miss traffic until observed latencies calibrate each width.
    SparseMoeStreamed,
}

/// Selected verification width and its predicted throughput breakdown.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftWidthDecision {
    pub verify_row_count: usize,
    pub expected_accepted_tokens: f64,
    pub expected_cost_ms: f64,
    pub expected_tokens_per_ms: f64,
}

#[derive(Debug, Clone, Copy)]
struct BetaBin {
    alpha: f64,
    beta: f64,
}

impl BetaBin {
    fn from_prior(mean: f64, strength: f64) -> Self {
        let clamped_mean = mean.clamp(0.05, 0.95);
        Self {
            alpha: strength * clamped_mean,
            beta: strength * (1.0 - clamped_mean),
        }
    }

    fn mean(&self) -> f64 {
        let total = self.alpha + self.beta;
        if total <= 0.0 || !total.is_finite() {
            return 0.0;
        }
        (self.alpha / total).clamp(0.0, 1.0)
    }

    fn observe(&mut self, was_accepted: bool, decay: f64) {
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

/// Shared online controller choosing verification width and `context_copy`
/// arbitration from calibrated acceptance and factored round latency.
#[derive(Debug, Clone)]
pub struct DraftPolicy {
    max_verify_rows: usize,
    global_scale_ms: f64,
    has_baseline_seed: bool,
    relative_cost_by_rows: [f64; MAXIMUM_POLICY_VERIFY_ROWS + 1],
    reliability_bins: [BetaBin; RELIABILITY_BIN_COUNT],
    copy_buckets: [BetaBin; COPY_BUCKET_COUNT],
    smoothed_neural_rate_tok_per_ms: Option<f64>,
    default_neural_tokens_per_base_step: f64,
}

impl DraftPolicy {
    #[must_use]
    pub fn new(profile: DraftTargetCostProfile, max_verify_rows: usize) -> Self {
        let clamped_max_rows = max_verify_rows.clamp(1, MAXIMUM_POLICY_VERIFY_ROWS);
        let default_neural_tokens_per_base_step = match profile {
            DraftTargetCostProfile::Dense => 2.8,
            DraftTargetCostProfile::SparseMoeResident => 1.8,
            DraftTargetCostProfile::SparseMoeStreamed => 1.3,
        };
        Self {
            max_verify_rows: clamped_max_rows,
            global_scale_ms: DEFAULT_UNSEEDED_STEP_MS,
            has_baseline_seed: false,
            relative_cost_by_rows: prior_relative_cost_curve(profile),
            reliability_bins: initial_reliability_bins(),
            copy_buckets: initial_copy_buckets(),
            smoothed_neural_rate_tok_per_ms: None,
            default_neural_tokens_per_base_step,
        }
    }

    /// Seeds the `T = 1` plain-step latency baseline from load/warmup timing
    /// so the user's first reply does not sacrifice drafting rounds to time
    /// plain decode.
    pub fn seed_baseline_step_ms(&mut self, baseline_step_ms: f64) {
        if !baseline_step_ms.is_finite() || baseline_step_ms <= 0.0 {
            return;
        }
        self.global_scale_ms = baseline_step_ms;
        self.has_baseline_seed = true;
    }

    #[must_use]
    pub const fn has_baseline_seed(&self) -> bool {
        self.has_baseline_seed
    }

    #[must_use]
    pub fn baseline_step_ms(&self) -> Option<f64> {
        self.has_baseline_seed.then_some(self.global_scale_ms)
    }

    /// Predicted round latency `s * b(T)` in milliseconds for `verify_row_count`.
    #[must_use]
    pub fn cost_ms(&self, verify_row_count: usize) -> f64 {
        let clamped_rows = verify_row_count.clamp(1, MAXIMUM_POLICY_VERIFY_ROWS);
        (self.global_scale_ms * self.relative_cost_by_rows[clamped_rows]).max(1e-6)
    }

    /// Maps a raw drafter/selector confidence in `[0, 1]` through its
    /// empirical Beta reliability bin; NaN or non-finite values map to `0.0`.
    #[must_use]
    pub fn calibrated_step_acceptance(&self, raw_confidence: f32) -> f64 {
        let Some(bin_index) = reliability_bin_index(raw_confidence) else {
            return 0.0;
        };
        self.reliability_bins[bin_index].mean()
    }

    /// Expected accepted tokens (including the guaranteed anchor token) for a
    /// linear causal chain of `verify_row_count` rows (`verify_row_count - 1`
    /// proposals after the anchor).
    #[must_use]
    pub fn expected_accepted_chain_tokens(
        &self,
        step_confidences: &[f32],
        verify_row_count: usize,
    ) -> f64 {
        let proposal_count = verify_row_count
            .saturating_sub(1)
            .min(step_confidences.len());
        let mut expected_tokens = 1.0;
        let mut cumulative_reach = 1.0;
        for &raw_confidence in &step_confidences[..proposal_count] {
            cumulative_reach *= self.calibrated_step_acceptance(raw_confidence);
            expected_tokens += cumulative_reach;
        }
        expected_tokens
    }

    /// Expected accepted tokens (including the guaranteed anchor token) for
    /// the first `verify_row_count - 1` nodes of a rooted draft tree whose
    /// `parent_indices` and `reach_probabilities` are in topological order.
    #[must_use]
    pub fn expected_accepted_tree_tokens(
        &self,
        parent_indices: &[Option<usize>],
        reach_probabilities: &[f32],
        verify_row_count: usize,
    ) -> f64 {
        let node_count = verify_row_count
            .saturating_sub(1)
            .min(parent_indices.len())
            .min(reach_probabilities.len());
        if node_count == 0 {
            return 1.0;
        }
        let mut calibrated_reach = Vec::with_capacity(node_count);
        let mut expected_tokens = 1.0;
        for node_index in 0..node_count {
            let parent_index = parent_indices[node_index];
            let (parent_raw_reach, parent_cal_reach) = match parent_index {
                Some(parent) if parent < node_index => {
                    (reach_probabilities[parent], calibrated_reach[parent])
                }
                _ => (1.0f32, 1.0f64),
            };
            let raw_reach = reach_probabilities[node_index];
            let conditional_confidence =
                if raw_reach.is_finite() && parent_raw_reach.is_finite() && parent_raw_reach > 1e-6
                {
                    (raw_reach / parent_raw_reach).clamp(0.0, 1.0)
                } else {
                    0.0
                };
            let node_cal_reach =
                parent_cal_reach * self.calibrated_step_acceptance(conditional_confidence);
            calibrated_reach.push(node_cal_reach);
            expected_tokens += node_cal_reach;
        }
        expected_tokens
    }

    /// Dynamic upper bound on verify rows from `MemoryLedger` working-set
    /// headroom so speculative verification never exceeds the active limit.
    #[must_use]
    pub fn headroom_capped_max_rows(
        &self,
        available_headroom_bytes: u64,
        marginal_bytes_per_extra_row: u64,
    ) -> usize {
        if marginal_bytes_per_extra_row == 0 {
            return self.max_verify_rows;
        }
        let extra_rows = usize::try_from(available_headroom_bytes / marginal_bytes_per_extra_row)
            .unwrap_or(usize::MAX);
        1usize.saturating_add(extra_rows).min(self.max_verify_rows)
    }

    /// Picks `T* = argmax_T E[accepted(T)] / cost_ms(T)` among discrete
    /// `candidate_widths` (preventing `mlx_buffer_cache` shape churn) bounded
    /// by `max_allowed_rows`, automatically falling back to `T* = 1` when no
    /// speculative width beats plain decode.
    #[must_use]
    pub fn select_verify_rows(
        &self,
        candidate_widths: &[usize],
        max_allowed_rows: usize,
        expected_tokens_for_width: impl Fn(usize) -> f64,
    ) -> DraftWidthDecision {
        let effective_cap = max_allowed_rows.clamp(1, self.max_verify_rows);
        let plain_cost_ms = self.cost_ms(1);
        let mut best_decision = DraftWidthDecision {
            verify_row_count: 1,
            expected_accepted_tokens: 1.0,
            expected_cost_ms: plain_cost_ms,
            expected_tokens_per_ms: 1.0 / plain_cost_ms,
        };
        let mut any_speculative_candidate_skipped_by_cap = false;
        let mut evaluated_effective_cap = false;
        for &candidate_rows in candidate_widths {
            if candidate_rows <= 1 {
                continue;
            }
            if candidate_rows > effective_cap {
                any_speculative_candidate_skipped_by_cap = true;
                continue;
            }
            if candidate_rows == effective_cap {
                evaluated_effective_cap = true;
            }
            self.consider_candidate_width(
                candidate_rows,
                &expected_tokens_for_width,
                &mut best_decision,
            );
        }
        // When headroom or tree length cuts between discrete buckets (e.g.
        // headroom_cap = 3 on &[1, 4, 6, 8]), evaluate `effective_cap` so we
        // do not fall off a cliff to plain decode.
        if any_speculative_candidate_skipped_by_cap && !evaluated_effective_cap && effective_cap > 1
        {
            self.consider_candidate_width(
                effective_cap,
                &expected_tokens_for_width,
                &mut best_decision,
            );
        }
        best_decision
    }

    fn consider_candidate_width(
        &self,
        candidate_rows: usize,
        expected_tokens_for_width: &impl Fn(usize) -> f64,
        best_decision: &mut DraftWidthDecision,
    ) {
        let raw_expected = expected_tokens_for_width(candidate_rows);
        if !raw_expected.is_finite() {
            return;
        }
        let expected_accepted_tokens = raw_expected.clamp(1.0, candidate_rows as f64);
        let expected_cost_ms = self.cost_ms(candidate_rows);
        let expected_tokens_per_ms = expected_accepted_tokens / expected_cost_ms;
        if beats_current_decision(expected_tokens_per_ms, candidate_rows, best_decision) {
            *best_decision = DraftWidthDecision {
                verify_row_count: candidate_rows,
                expected_accepted_tokens,
                expected_cost_ms,
                expected_tokens_per_ms,
            };
        }
    }

    /// Selects the optimal causal-chain verify width bounded by headroom.
    #[must_use]
    pub fn select_chain_verify_rows(
        &self,
        candidate_widths: &[usize],
        step_confidences: &[f32],
        available_headroom_bytes: u64,
        marginal_bytes_per_extra_row: u64,
    ) -> DraftWidthDecision {
        let headroom_cap =
            self.headroom_capped_max_rows(available_headroom_bytes, marginal_bytes_per_extra_row);
        let max_chain_rows = (step_confidences.len() + 1).min(headroom_cap);
        self.select_verify_rows(candidate_widths, max_chain_rows, |rows| {
            self.expected_accepted_chain_tokens(step_confidences, rows)
        })
    }

    /// Selects the optimal draft-tree verify width bounded by headroom.
    #[must_use]
    pub fn select_tree_verify_rows(
        &self,
        candidate_widths: &[usize],
        parent_indices: &[Option<usize>],
        reach_probabilities: &[f32],
        available_headroom_bytes: u64,
        marginal_bytes_per_extra_row: u64,
    ) -> DraftWidthDecision {
        let headroom_cap =
            self.headroom_capped_max_rows(available_headroom_bytes, marginal_bytes_per_extra_row);
        let max_tree_rows =
            (parent_indices.len().min(reach_probabilities.len()) + 1).min(headroom_cap);
        self.select_verify_rows(candidate_widths, max_tree_rows, |rows| {
            self.expected_accepted_tree_tokens(parent_indices, reach_probabilities, rows)
        })
    }

    /// Updates the factored latency model from one observed verify or plain step.
    pub fn observe_latency(&mut self, verify_row_count: usize, elapsed_ms: f64) {
        if verify_row_count == 0
            || verify_row_count > MAXIMUM_POLICY_VERIFY_ROWS
            || !elapsed_ms.is_finite()
            || elapsed_ms <= 0.0
        {
            return;
        }
        if verify_row_count == 1 {
            self.global_scale_ms = if self.has_baseline_seed {
                ema(self.global_scale_ms, elapsed_ms, GLOBAL_SCALE_DIRECT_ALPHA)
            } else {
                elapsed_ms
            };
            self.has_baseline_seed = true;
            return;
        }
        let prior_relative = self.relative_cost_by_rows[verify_row_count];
        if !self.has_baseline_seed || elapsed_ms < self.global_scale_ms * 0.90 {
            // A multi-row verify pass cannot beat a 1-row plain step by >10%;
            // if it does, the earlier T=1 seed was cold/preempted, so re-anchor `s`
            // without distorting `b(T)` from the stale scale.
            self.global_scale_ms = (elapsed_ms / prior_relative).max(1e-3);
            self.has_baseline_seed = true;
            return;
        }
        let implied_scale = (elapsed_ms / prior_relative).max(1e-3);
        self.global_scale_ms = ema(
            self.global_scale_ms,
            implied_scale,
            GLOBAL_SCALE_DRIFT_ALPHA,
        );
        // Only update the relative shape `b(T)` once `elapsed_ms` is at least
        // `global_scale_ms`; otherwise a temporarily high `s` (e.g. a cold or
        // preempted T=1 spike) would crush `b(T)` down to 1.0 and starve wider
        // candidate buckets from ever being tried again.
        if elapsed_ms >= self.global_scale_ms {
            let observed_relative = (elapsed_ms / self.global_scale_ms)
                .clamp(MINIMUM_RELATIVE_COST, MAXIMUM_RELATIVE_COST);
            self.relative_cost_by_rows[verify_row_count] =
                ema(prior_relative, observed_relative, RELATIVE_SHAPE_ALPHA);
        }
    }

    /// Updates Beta reliability bins along the verified prefix up to and
    /// including the first mismatch; trailing positions after a mismatch were
    /// not conditioned on a matched prefix and are excluded.
    pub fn observe_chain_outcomes(
        &mut self,
        step_confidences: &[f32],
        accepted_proposal_count: usize,
    ) {
        let matched_count = accepted_proposal_count.min(step_confidences.len());
        for &confidence in &step_confidences[..matched_count] {
            if let Some(bin_index) = reliability_bin_index(confidence) {
                self.reliability_bins[bin_index].observe(true, RELIABILITY_DECAY);
            }
        }
        if matched_count < step_confidences.len()
            && let Some(bin_index) = reliability_bin_index(step_confidences[matched_count])
        {
            self.reliability_bins[bin_index].observe(false, RELIABILITY_DECAY);
        }
    }

    /// Records latency, acceptance calibration, and neural throughput from one
    /// completed speculative round.
    pub fn observe_round(
        &mut self,
        verify_row_count: usize,
        elapsed_ms: f64,
        step_confidences: &[f32],
        accepted_proposal_count: usize,
    ) {
        self.observe_latency(verify_row_count, elapsed_ms);
        self.observe_chain_outcomes(step_confidences, accepted_proposal_count);
        self.observe_neural_throughput(accepted_proposal_count.saturating_add(1), elapsed_ms);
    }

    /// Records observed neural round token rate (`kept_rows / elapsed_ms`) for
    /// `context_copy` arbitration.
    pub fn observe_neural_throughput(&mut self, kept_rows: usize, elapsed_ms: f64) {
        if kept_rows == 0 || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let observed_rate = kept_rows as f64 / elapsed_ms;
        self.smoothed_neural_rate_tok_per_ms = Some(match self.smoothed_neural_rate_tok_per_ms {
            Some(previous_rate) => ema(previous_rate, observed_rate, NEURAL_RATE_EMA_ALPHA),
            None => observed_rate,
        });
    }

    /// Current empirical neural drafter token rate (`tokens / ms`), falling
    /// back to a profile-informed prior until the first neural round completes.
    #[must_use]
    pub fn smoothed_neural_rate_tok_per_ms(&self) -> f64 {
        self.smoothed_neural_rate_tok_per_ms
            .unwrap_or_else(|| self.default_neural_tokens_per_base_step / self.cost_ms(1))
    }

    /// Empirical per-token acceptance probability for `context_copy` proposals
    /// in the bucket covering `match_length`.
    #[must_use]
    pub fn context_copy_bucket_acceptance(&self, match_length: usize) -> f64 {
        self.copy_buckets[copy_bucket_index(match_length)].mean()
    }

    /// Returns `true` when `context_copy`'s calibrated rate
    /// `E_copy(k + 1) / cost_ms(k + 1)` exceeds `neural_expected_rate_tok_per_ms`
    /// by `CONTEXT_COPY_SAFETY_MARGIN` (`1.03x`).
    #[must_use]
    pub fn should_prefer_context_copy(
        &self,
        match_length: usize,
        proposed_copy_tokens: usize,
        neural_expected_rate_tok_per_ms: f64,
    ) -> bool {
        if proposed_copy_tokens == 0
            || !neural_expected_rate_tok_per_ms.is_finite()
            || neural_expected_rate_tok_per_ms < 0.0
        {
            return false;
        }
        let copy_verify_rows = proposed_copy_tokens
            .saturating_add(1)
            .min(MAXIMUM_POLICY_VERIFY_ROWS);
        let effective_copy_tokens = copy_verify_rows.saturating_sub(1);
        let step_accept = self.context_copy_bucket_acceptance(match_length);
        let expected_copy_tokens = geometric_expected_tokens(step_accept, effective_copy_tokens);
        let copy_rate = expected_copy_tokens / self.cost_ms(copy_verify_rows);
        let baseline_floor = neural_expected_rate_tok_per_ms.max(1.0 / self.cost_ms(1));
        copy_rate > baseline_floor * CONTEXT_COPY_SAFETY_MARGIN
    }

    /// Updates empirical acceptance for `context_copy`'s match-length bucket.
    pub fn observe_context_copy(
        &mut self,
        match_length: usize,
        proposed_copy_tokens: usize,
        accepted_copy_tokens: usize,
    ) {
        if proposed_copy_tokens == 0 {
            return;
        }
        let bucket = &mut self.copy_buckets[copy_bucket_index(match_length)];
        let accepted = accepted_copy_tokens.min(proposed_copy_tokens);
        for _ in 0..accepted {
            bucket.observe(true, COPY_BUCKET_DECAY);
        }
        if accepted < proposed_copy_tokens {
            bucket.observe(false, COPY_BUCKET_DECAY);
        }
    }
}

fn prior_relative_cost_curve(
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
            // plain decode on resident Qwen4-35B-A3B (`15.3 ms` at T=1 -> `23.7 ms`
            // at T=4 -> `29.0 ms` at T=6 -> `35.8 ms` at T=8).
            let measured_low: [f64; 9] = [1.0, 1.0, 1.20, 1.38, 1.55, 1.72, 1.90, 2.12, 2.34];
            relative[..9].copy_from_slice(&measured_low);
            for (rows, entry) in relative.iter_mut().enumerate().skip(9) {
                *entry = 2.34 + 0.22 * (rows - 8) as f64;
            }
        }
        DraftTargetCostProfile::SparseMoeStreamed => {
            for (rows, entry) in relative.iter_mut().enumerate().skip(2) {
                *entry = 1.0 + 0.25 * (rows - 1) as f64;
            }
        }
    }
    relative
}

fn initial_reliability_bins() -> [BetaBin; RELIABILITY_BIN_COUNT] {
    std::array::from_fn(|bin_index| {
        let midpoint = (bin_index as f64 + 0.5) / RELIABILITY_BIN_COUNT as f64;
        BetaBin::from_prior(midpoint, RELIABILITY_PRIOR_STRENGTH)
    })
}

fn initial_copy_buckets() -> [BetaBin; COPY_BUCKET_COUNT] {
    // Conservative priors across match lengths `<6`, `6..12`, `12..24`, `>=24`.
    let prior_means = [0.25, 0.55, 0.78, 0.90];
    std::array::from_fn(|bucket_index| {
        BetaBin::from_prior(prior_means[bucket_index], COPY_BUCKET_PRIOR_STRENGTH)
    })
}

fn reliability_bin_index(raw_confidence: f32) -> Option<usize> {
    if !raw_confidence.is_finite() {
        return None;
    }
    let clamped = f64::from(raw_confidence).clamp(0.0, 1.0);
    let scaled = (clamped * RELIABILITY_BIN_COUNT as f64).floor() as usize;
    Some(scaled.min(RELIABILITY_BIN_COUNT - 1))
}

fn copy_bucket_index(match_length: usize) -> usize {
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

fn geometric_expected_tokens(step_accept: f64, proposed_tokens: usize) -> f64 {
    let clamped_accept = step_accept.clamp(0.0, 1.0);
    let mut expected = 1.0;
    let mut reach = 1.0;
    for _ in 0..proposed_tokens {
        reach *= clamped_accept;
        expected += reach;
    }
    expected
}

fn beats_current_decision(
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

fn ema(previous: f64, observation: f64, alpha: f64) -> f64 {
    previous + alpha * (observation - previous)
}
