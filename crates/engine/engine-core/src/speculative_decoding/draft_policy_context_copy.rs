//! Context-copy arbitration state and `DraftPolicy` methods: calibrated
//! match-length acceptance buckets, skipped neural drafter latency tracking,
//! and direct verify-only latency learning for zero-drafter `context_copy`
//! rounds (#3448).

use super::draft_policy::{
    CONTEXT_COPY_SAFETY_MARGIN, DraftPolicy, MAXIMUM_POLICY_VERIFY_ROWS,
    headroom_capped_rows_with_ceiling,
};
use super::draft_policy_priors::{
    BetaBin, COPY_BUCKET_COUNT, copy_bucket_index, geometric_expected_tokens, initial_copy_buckets,
    winsorized_ema_latency,
};

const COPY_BUCKET_DECAY: f64 = 0.98;
const NEURAL_DRAFT_MS_EMA_ALPHA: f64 = 0.15;
const COPY_VERIFY_MS_EMA_ALPHA: f64 = 0.20;

/// Calibrated acceptance and verify-only cost state for `context_copy`
/// arbitration against a neural drafter.
#[derive(Debug, Clone)]
pub(super) struct ContextCopyArbitration {
    copy_buckets: [BetaBin; COPY_BUCKET_COUNT],
    smoothed_neural_draft_ms: Option<f64>,
    copy_verify_cost_by_rows: [Option<f64>; MAXIMUM_POLICY_VERIFY_ROWS + 1],
}

impl ContextCopyArbitration {
    pub(super) fn new() -> Self {
        Self {
            copy_buckets: initial_copy_buckets(),
            smoothed_neural_draft_ms: None,
            copy_verify_cost_by_rows: [None; MAXIMUM_POLICY_VERIFY_ROWS + 1],
        }
    }

    pub(super) fn reset_latencies(&mut self) {
        self.smoothed_neural_draft_ms = None;
        self.copy_verify_cost_by_rows = [None; MAXIMUM_POLICY_VERIFY_ROWS + 1];
    }
}

impl DraftPolicy {
    /// Dynamic upper bound on `context_copy` verify rows from `MemoryLedger`
    /// headroom, bounded by `MAXIMUM_POLICY_VERIFY_ROWS` rather than the
    /// neural drafter's `node_budget` so wide verbatim copy windows are not
    /// artificially truncated on MoE DFlash2 targets (#3448).
    #[must_use]
    pub fn headroom_capped_copy_rows(&self, headroom_bytes: u64, bytes_per_row: u64) -> usize {
        headroom_capped_rows_with_ceiling(headroom_bytes, bytes_per_row, MAXIMUM_POLICY_VERIFY_ROWS)
    }

    /// Records measured neural drafter forward latency (`stages.draft`) so
    /// zero-drafter `context_copy` skips are not double-charged for drafter
    /// time they bypass (#3448).
    pub fn observe_neural_draft_latency(&mut self, draft_elapsed_ms: f64) {
        if !draft_elapsed_ms.is_finite() || draft_elapsed_ms <= 0.0 {
            return;
        }
        let ceiling_ms = self.cost_ms(1) * 2.0;
        self.context_copy.smoothed_neural_draft_ms = Some(winsorized_ema_latency(
            self.context_copy.smoothed_neural_draft_ms,
            draft_elapsed_ms,
            ceiling_ms,
            NEURAL_DRAFT_MS_EMA_ALPHA,
        ));
    }

    /// Records direct verify-only latency of a completed `context_copy` round
    /// without mixing it into the neural drafter's `relative_cost_by_rows`.
    pub fn observe_context_copy_latency(
        &mut self,
        verify_row_count: usize,
        verify_elapsed_ms: f64,
    ) {
        if !(2..=MAXIMUM_POLICY_VERIFY_ROWS).contains(&verify_row_count)
            || !verify_elapsed_ms.is_finite()
            || verify_elapsed_ms <= 0.0
        {
            return;
        }
        let ceiling_ms = self.cost_ms(verify_row_count) * 2.0;
        self.context_copy.copy_verify_cost_by_rows[verify_row_count] =
            Some(winsorized_ema_latency(
                self.context_copy.copy_verify_cost_by_rows[verify_row_count],
                verify_elapsed_ms,
                ceiling_ms,
                COPY_VERIFY_MS_EMA_ALPHA,
            ));
    }

    /// Predicted verify-only latency in milliseconds for a `context_copy`
    /// round of `verify_row_count` rows, using measured copy verify latency
    /// once observed and otherwise removing the skipped neural drafter tax.
    #[must_use]
    pub fn context_copy_cost_ms(&self, verify_row_count: usize) -> f64 {
        let clamped_rows = verify_row_count.clamp(1, MAXIMUM_POLICY_VERIFY_ROWS);
        let plain_floor_ms = self.cost_ms(1);
        if clamped_rows == 1 {
            return plain_floor_ms;
        }
        if let Some(measured_copy_ms) = self.context_copy.copy_verify_cost_by_rows[clamped_rows] {
            return measured_copy_ms.max(plain_floor_ms);
        }
        let draft_overhead_ms = self.context_copy.smoothed_neural_draft_ms.unwrap_or(0.0);
        (self.cost_ms(clamped_rows) - draft_overhead_ms).max(plain_floor_ms)
    }

    /// Empirical per-token acceptance probability for `context_copy` proposals
    /// in the bucket covering `match_length`.
    #[must_use]
    pub fn context_copy_bucket_acceptance(&self, match_length: usize) -> f64 {
        self.context_copy.copy_buckets[copy_bucket_index(match_length)].mean()
    }

    /// Returns `true` when `context_copy`'s calibrated rate
    /// `E_copy(k + 1) / context_copy_cost_ms(k + 1)` exceeds
    /// `neural_expected_rate_tok_per_ms` by `CONTEXT_COPY_SAFETY_MARGIN` (`1.03x`).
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
        let copy_rate = expected_copy_tokens / self.context_copy_cost_ms(copy_verify_rows);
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
        let bucket = &mut self.context_copy.copy_buckets[copy_bucket_index(match_length)];
        let accepted = accepted_copy_tokens.min(proposed_copy_tokens);
        for _ in 0..accepted {
            bucket.observe(true, COPY_BUCKET_DECAY);
        }
        if accepted < proposed_copy_tokens {
            bucket.observe(false, COPY_BUCKET_DECAY);
        }
    }
}
