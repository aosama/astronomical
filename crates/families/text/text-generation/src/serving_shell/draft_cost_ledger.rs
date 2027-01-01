//! Owner-thread exponentially smoothed draft-round and plain-token timing
//! ledger implementing [`DraftRoundCostLedger`] for [`HybridLoadedModel`].

use std::cell::Cell;
use std::time::Duration;

use crate::speculative::draft_round_payoff::DraftRoundCostLedger;

const EMA_NEW_SAMPLE_WEIGHT: f64 = 0.25;
const STALE_ROUNDS_WITHOUT_PLAIN_SAMPLE: u32 = 128;

/// Smoothed model-level timing ledger shared across requests on one loaded
/// hybrid model so [`crate::speculative::draft_round_payoff::DraftRoundPayoff`]
/// computes break-even tokens/round from measured hardware timings.
#[derive(Debug, Default)]
pub struct HybridDraftRoundCostLedger {
    smoothed_plain_ms: Cell<Option<f64>>,
    plain_sample_count: Cell<u32>,
    rounds_since_plain_sample: Cell<u32>,
    smoothed_round_ms: Cell<Option<f64>>,
    smoothed_tokens_per_round: Cell<Option<f64>>,
}

impl HybridDraftRoundCostLedger {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            smoothed_plain_ms: Cell::new(None),
            plain_sample_count: Cell::new(0),
            rounds_since_plain_sample: Cell::new(0),
            smoothed_round_ms: Cell::new(None),
            smoothed_tokens_per_round: Cell::new(None),
        }
    }
}

fn update_ema(slot: &Cell<Option<f64>>, observed: f64) {
    if !observed.is_finite() || observed <= 0.0 {
        return;
    }
    let next = match slot.get() {
        Some(existing) => {
            existing * (1.0 - EMA_NEW_SAMPLE_WEIGHT) + observed * EMA_NEW_SAMPLE_WEIGHT
        }
        None => observed,
    };
    slot.set(Some(next));
}

impl DraftRoundCostLedger for HybridDraftRoundCostLedger {
    fn record_plain_token(&self, elapsed: Duration) {
        update_ema(&self.smoothed_plain_ms, elapsed.as_secs_f64() * 1_000.0);
        self.plain_sample_count
            .set(self.plain_sample_count.get().saturating_add(1));
        self.rounds_since_plain_sample.set(0);
    }

    fn plain_token_sample_count(&self) -> u32 {
        self.plain_sample_count.get()
    }

    fn plain_token_timing_is_stale(&self) -> bool {
        self.rounds_since_plain_sample.get() >= STALE_ROUNDS_WITHOUT_PLAIN_SAMPLE
    }

    fn record_round(&self, elapsed: Duration) {
        update_ema(&self.smoothed_round_ms, elapsed.as_secs_f64() * 1_000.0);
        self.rounds_since_plain_sample
            .set(self.rounds_since_plain_sample.get().saturating_add(1));
    }

    fn record_tokens_a_round(&self, tokens_a_round: f64) {
        update_ema(&self.smoothed_tokens_per_round, tokens_a_round);
    }

    fn round_milliseconds(&self) -> Option<f64> {
        self.smoothed_round_ms.get()
    }

    fn plain_token_milliseconds(&self) -> Option<f64> {
        self.smoothed_plain_ms.get()
    }

    fn break_even_tokens_a_round(&self) -> Option<f64> {
        let round_ms = self.smoothed_round_ms.get()?;
        let plain_ms = self.smoothed_plain_ms.get()?;
        (plain_ms > 0.0).then_some((round_ms / plain_ms).max(1.0))
    }
}

#[cfg(test)]
#[path = "draft_cost_ledger_tests.rs"]
mod draft_cost_ledger_tests;
