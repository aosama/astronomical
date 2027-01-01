use std::time::Duration;

use super::HybridDraftRoundCostLedger;
use crate::speculative::draft_round_payoff::DraftRoundCostLedger;

#[test]
fn should_compute_break_even_tokens_per_round_from_plain_and_round_samples() {
    let ledger = HybridDraftRoundCostLedger::new();
    assert_eq!(ledger.break_even_tokens_a_round(), None);

    ledger.record_plain_token(Duration::from_millis(20));
    ledger.record_round(Duration::from_millis(50));
    ledger.record_tokens_a_round(3.0);

    assert_eq!(ledger.plain_token_sample_count(), 1);
    let break_even = ledger
        .break_even_tokens_a_round()
        .expect("break-even resolves");
    assert!((break_even - 2.5).abs() < 1e-6);
}

#[test]
fn should_ignore_zero_durations_and_mark_plain_timing_stale_after_boundary_rounds() {
    let ledger = HybridDraftRoundCostLedger::new();
    // Negative: zero duration is ignored.
    ledger.record_plain_token(Duration::ZERO);
    assert_eq!(ledger.plain_token_milliseconds(), None);

    ledger.record_plain_token(Duration::from_millis(10));
    for _ in 0..127 {
        ledger.record_round(Duration::from_millis(25));
    }
    assert!(!ledger.plain_token_timing_is_stale());

    // Boundary: 128th round without a fresh plain sample marks timing stale.
    ledger.record_round(Duration::from_millis(25));
    assert!(ledger.plain_token_timing_is_stale());

    ledger.record_plain_token(Duration::from_millis(12));
    assert!(!ledger.plain_token_timing_is_stale());
}
