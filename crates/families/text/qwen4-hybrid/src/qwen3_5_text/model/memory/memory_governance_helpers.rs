//! Re-exports of generic memory-governance helpers from `astro-expert-cache`
//! plus Qwen3.5's drafter-room reservation check.

pub(in crate::qwen3_5_text::model) use ::astro_expert_cache::governance::{
    ExpertTableTrim, larger_of_what_was_measured, ledger_phase_for, log_ledger_reading,
};
use memory_policy::ledger::LedgerPhase;

/// Decides whether the active memory ceiling can host a paired drafter after
/// evicting all reclaimable weights. Pure helper so floor-band behavior is
/// directly unit-testable without a GPU.
#[must_use]
pub(in crate::qwen3_5_text::model) fn drafter_room_decision_for_governed_limit(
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

impl crate::qwen3_5_text::model::Qwen3_5Model {
    /// Checks whether the governed memory limit leaves room for the drafter
    /// reservation that `reserve_room_for_a_loading_drafter` just applied.
    pub(in crate::qwen3_5_text::model) fn drafter_room_decision_after_reservation(
        &self,
        drafter_load_bytes: u64,
    ) -> crate::qwen3_5_core::draft_tree_decode::draft_round_target::DrafterRoomDecision {
        let limit_bytes = self.memory_facts().mlx_active_memory_ceiling_bytes();
        let required_ceiling_bytes =
            crate::qwen3_5_text::geometry_safe_minimum_mlx_memory_ceiling_bytes(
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
