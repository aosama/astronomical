//! Thin re-export of `text_generation::speculative::draft_round_payoff` with
//! a `DraftRoundCostLedger` adapter for `qwen-backbone`'s `DraftRoundCosts`.

use std::time::Duration;

use text_generation::speculative::draft_round_payoff::DraftRoundCostLedger;
pub(in crate::qwen3_5_text::inference_execution) use text_generation::speculative::draft_round_payoff::{
    DraftRoundPayoff, NextReplyStep,
};

use crate::qwen3_5_text::model::draft_round_costs::DraftRoundCosts;

/// Adapter exposing `qwen-backbone`'s `DraftRoundCosts` through
/// `text_generation::speculative::draft_round_payoff::DraftRoundCostLedger`.
pub(in crate::qwen3_5_text::inference_execution) struct BackboneDraftRoundCosts<'costs>(
    pub(in crate::qwen3_5_text::inference_execution) &'costs DraftRoundCosts,
);

impl DraftRoundCostLedger for BackboneDraftRoundCosts<'_> {
    fn record_plain_token(&self, elapsed: Duration) {
        self.0.record_plain_token(elapsed);
    }

    fn plain_token_sample_count(&self) -> u32 {
        self.0.plain_token_sample_count()
    }

    fn plain_token_timing_is_stale(&self) -> bool {
        self.0.plain_token_timing_is_stale()
    }

    fn record_round(&self, elapsed: Duration) {
        self.0.record_round(elapsed);
    }

    fn record_tokens_a_round(&self, tokens_a_round: f64) {
        self.0.record_tokens_a_round(tokens_a_round);
    }

    fn round_milliseconds(&self) -> Option<f64> {
        self.0.round_milliseconds()
    }

    fn plain_token_milliseconds(&self) -> Option<f64> {
        self.0.plain_token_milliseconds()
    }

    fn break_even_tokens_a_round(&self) -> Option<f64> {
        self.0.break_even_tokens_a_round()
    }
}
