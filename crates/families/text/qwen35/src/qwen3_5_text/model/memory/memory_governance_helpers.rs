//! Small ledger-mapping and diagnostic helpers for `memory_governance`.

use memory_policy::ledger::{LedgerPhase, LedgerReading};

use crate::MemoryPhase;

/// The larger of two measurements of the same thing, either of which may
/// not exist yet.
pub(in crate::qwen3_5_text::model) const fn larger_of_what_was_measured(
    first_measurement_bytes: Option<u64>,
    second_measurement_bytes: Option<u64>,
) -> Option<u64> {
    match (first_measurement_bytes, second_measurement_bytes) {
        (Some(first_bytes), Some(second_bytes)) => Some(if first_bytes > second_bytes {
            first_bytes
        } else {
            second_bytes
        }),
        (Some(only_bytes), None) | (None, Some(only_bytes)) => Some(only_bytes),
        (None, None) => None,
    }
}

/// Maps the engine's phase onto the ledger's. Generation preparation runs
/// between the two and is not a forward the governor measures.
pub(in crate::qwen3_5_text::model) fn ledger_phase_for(
    memory_phase: MemoryPhase,
    forward_token_count: usize,
) -> Option<LedgerPhase> {
    match memory_phase {
        MemoryPhase::Prefill => Some(LedgerPhase::ReadingPrompt {
            span_token_count: u32::try_from(forward_token_count).unwrap_or(u32::MAX),
        }),
        MemoryPhase::Decode => Some(LedgerPhase::WritingReply),
        MemoryPhase::GenerationPreparation | MemoryPhase::Idle => None,
    }
}

pub(in crate::qwen3_5_text::model) fn log_ledger_reading(
    ledger_phase: LedgerPhase,
    ledger_reading: &LedgerReading,
) {
    tracing::debug!(
        ?ledger_phase,
        limit_bytes = ledger_reading.accounts.limit_bytes,
        context_bytes = ledger_reading.accounts.context_bytes,
        mlx_working_buffer_bytes = ledger_reading.accounts.mlx_working_buffer_bytes,
        stream_slot_bytes = ledger_reading.accounts.stream_slot_bytes,
        margin_bytes = ledger_reading.accounts.margin_bytes,
        kept_weight_capacity_bytes = ledger_reading.accounts.kept_weight_capacity_bytes,
        held_kept_weight_bytes = ledger_reading.held_memory.kept_weight_bytes,
        held_context_bytes = ledger_reading.held_memory.context_bytes,
        expected_active_bytes = ledger_reading.reconciliation.expected_active_bytes,
        actual_active_bytes = ledger_reading.reconciliation.actual_active_bytes,
        unaccounted_bytes = ledger_reading.reconciliation.unaccounted_bytes,
        overcounted_bytes = ledger_reading.reconciliation.overcounted_bytes,
        kept_over_capacity_bytes = ledger_reading.reconciliation.kept_over_capacity_bytes,
        step_peak_beyond_held_bytes = ledger_reading.step_peak_beyond_held_bytes,
        "the memory governor measured one forward"
    );
}
