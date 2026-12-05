use memory_policy::ledger::LedgerPhase;

use super::super::prefill_complete_layer_prefetch::sparse_short_prompt_stream_slot_bytes;
use super::{larger_of_what_was_measured, ledger_phase_for};
use crate::{MemoryPhase, ModelMemoryGeometry};

#[test]
fn should_govern_a_prompt_forward_as_reading_at_its_token_count() {
    assert_eq!(
        ledger_phase_for(MemoryPhase::Prefill, 4_096),
        Some(LedgerPhase::ReadingPrompt {
            span_token_count: 4_096
        })
    );
}

#[test]
fn should_govern_a_reply_forward_as_writing() {
    assert_eq!(
        ledger_phase_for(MemoryPhase::Decode, 1),
        Some(LedgerPhase::WritingReply)
    );
}

#[test]
fn should_not_govern_phases_that_run_no_measured_forward() {
    assert_eq!(
        ledger_phase_for(MemoryPhase::GenerationPreparation, 1),
        None
    );
    assert_eq!(ledger_phase_for(MemoryPhase::Idle, 0), None);
}

#[test]
fn should_cap_an_absurd_token_count_instead_of_wrapping() {
    assert_eq!(
        ledger_phase_for(MemoryPhase::Prefill, usize::MAX),
        Some(LedgerPhase::ReadingPrompt {
            span_token_count: u32::MAX
        })
    );
}

#[test]
fn should_take_the_larger_of_two_measurements() {
    assert_eq!(larger_of_what_was_measured(Some(3), Some(7)), Some(7));
    assert_eq!(larger_of_what_was_measured(Some(7), Some(3)), Some(7));
}

#[test]
fn should_take_the_only_measurement_there_is() {
    assert_eq!(larger_of_what_was_measured(Some(5), None), Some(5));
    assert_eq!(larger_of_what_was_measured(None, Some(5)), Some(5));
}

#[test]
fn should_report_nothing_measured_when_neither_exists() {
    assert_eq!(larger_of_what_was_measured(None, None), None);
}

fn ornith_like_geometry() -> ModelMemoryGeometry {
    ModelMemoryGeometry {
        model_core_payload_bytes: 2_877 << 20,
        complete_expert_payload_bytes: 18_688 << 20,
        largest_complete_expert_layer_bytes: 816 << 20,
        largest_routed_expert_page_bytes: (816 << 20) / 32,
        sequence_state_bytes_per_token: 40 << 10,
    }
}

#[test]
fn should_scale_stream_slot_for_very_short_sparse_prompts() {
    let geometry = ornith_like_geometry();
    assert_eq!(
        sparse_short_prompt_stream_slot_bytes(10, 8, 256, geometry),
        Some(10 * geometry.largest_routed_expert_page_bytes)
    );
}

#[test]
fn should_cap_short_sparse_prompt_stream_slot_at_one_complete_layer() {
    let geometry = ornith_like_geometry();
    assert_eq!(
        sparse_short_prompt_stream_slot_bytes(64, 8, 256, geometry),
        Some(geometry.largest_complete_expert_layer_bytes)
    );
}

#[test]
fn should_use_full_two_slot_reserve_when_prompt_routes_complete_layer() {
    let geometry = ornith_like_geometry();
    // 256 tokens * 8 experts/token == 8 * 256 expert_capacity -> complete-layer streaming + read-ahead.
    assert_eq!(
        sparse_short_prompt_stream_slot_bytes(256, 8, 256, geometry),
        None
    );
    assert_eq!(
        sparse_short_prompt_stream_slot_bytes(5_000, 8, 256, geometry),
        None
    );
}
