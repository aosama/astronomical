//! Small ledger-mapping and diagnostic helpers for `memory_governance`.

use memory_policy::ledger::{LedgerPhase, LedgerReading};

use crate::MemoryPhase;

/// How the `astro_expert_cache` gives back what no longer fits.
#[derive(Clone, Copy)]
pub(in crate::model) enum ExpertTableTrim {
    /// Whole layer tables, least occupied first. Free, so the capacity moves
    /// the governor makes on its own at every request start and prompt span
    /// pay nothing. Rebuilding tables there instead cost 36 to 44% of prompt
    /// reading on a 35B-A3B at 16 GB.
    WholeTables,
    /// Sheds cold and unused slots from the widest surplus tables in batched
    /// GPU waves during `LedgerPhase::WritingReply` so decode capacity dips
    /// never evict a whole layer's warm table out of `in_graph_table_serving`
    /// or starve a recreated table into `CannotSeatEveryExpert` refusals.
    PreserveDecodeTables,
    /// Every layer rebuilt holding its most-demanded experts
    /// (`hot_expert_trim`, issue #2681). It costs a copy of each table it
    /// shrinks, so it is paid only when the person changes the limit: whole
    /// tables there left a lowered `astro_expert_cache` with layers empty and the reply
    /// streaming them on every token.
    KeepEachLayersHotExperts,
}

/// The larger of two measurements of the same thing, either of which may
/// not exist yet.
pub(in crate::model) const fn larger_of_what_was_measured(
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
pub(in crate::model) fn ledger_phase_for(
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

/// Decides whether the active memory ceiling can host a paired drafter after
/// evicting all reclaimable weights. Pure helper so floor-band behavior is
/// directly unit-testable without a GPU.
#[must_use]
pub(in crate::model) fn drafter_room_decision_for_governed_limit(
    limit_bytes: u64,
    required_ceiling_bytes: u64,
    idle_shortfall_bytes: u64,
    writing_reply_shortfall_bytes: u64,
    drafter_load_bytes: u64,
) -> crate::qwen3_5_core::draft_tree_decode::draft_round_target::DrafterRoomDecision {
    use crate::qwen3_5_core::draft_tree_decode::draft_round_target::DrafterRoomDecision;
    if limit_bytes == 0 {
        return DrafterRoomDecision::RoomSecured;
    }
    let ceiling_shortfall = required_ceiling_bytes.saturating_sub(limit_bytes);
    let shortfall = ceiling_shortfall
        .max(idle_shortfall_bytes)
        .max(writing_reply_shortfall_bytes);
    if shortfall == 0 {
        return DrafterRoomDecision::RoomSecured;
    }
    DrafterRoomDecision::InsufficientRoom {
        free_bytes: drafter_load_bytes.saturating_sub(shortfall),
        required_bytes: drafter_load_bytes,
    }
}

impl crate::model::Qwen3_5Model {
    /// Checks whether the governed memory limit leaves room for the drafter
    /// reservation that `reserve_room_for_a_loading_drafter` just applied.
    pub(in crate::model) fn drafter_room_decision_after_reservation(
        &self,
        drafter_load_bytes: u64,
    ) -> crate::qwen3_5_core::draft_tree_decode::draft_round_target::DrafterRoomDecision {
        let limit_bytes = self.memory_facts().mlx_active_memory_ceiling_bytes();
        let required_ceiling_bytes = crate::geometry_safe_minimum_mlx_memory_ceiling_bytes(
            &self.geometry_with_drafting_head(self.memory_facts().model_geometry()),
        );
        let (idle_shortfall_bytes, writing_reply_shortfall_bytes) = self
            .governed_memory
            .governor
            .borrow()
            .as_ref()
            .map_or((0, 0), |memory_governor| {
                (
                    memory_governor.accounts().shortfall_bytes,
                    memory_governor
                        .accounts_while(LedgerPhase::WritingReply, 0)
                        .shortfall_bytes,
                )
            });
        drafter_room_decision_for_governed_limit(
            limit_bytes,
            required_ceiling_bytes,
            idle_shortfall_bytes,
            writing_reply_shortfall_bytes,
            drafter_load_bytes,
        )
    }
}

pub(in crate::model) fn log_ledger_reading(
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
