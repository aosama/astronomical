use engine_core::memory::MemoryPhase;
use memory_policy::ledger::{LedgerAccounts, LedgerPhase, MemoryGovernor, ModelMemoryShape};

use super::super::governed_leases::{
    layer_major_group_workspace_budget_bytes, prompt_read_ahead_mlx_buffer_cache_headroom_bytes,
};
use super::{larger_of_what_was_measured, ledger_phase_for};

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

#[test]
fn should_gate_and_cap_prompt_read_ahead_mlx_buffer_cache_headroom_lease() {
    let one_gb = 1_u64 << 30;
    let working_buffer_bytes = 2_000_u64 << 20;
    let initial_capacity_bytes = 24_u64 << 30;
    assert_eq!(
        prompt_read_ahead_mlx_buffer_cache_headroom_bytes(
            0,
            initial_capacity_bytes,
            working_buffer_bytes,
            one_gb
        ),
        0
    );
    assert_eq!(
        prompt_read_ahead_mlx_buffer_cache_headroom_bytes(1, 0, working_buffer_bytes, one_gb),
        0
    );
    assert_eq!(
        prompt_read_ahead_mlx_buffer_cache_headroom_bytes(
            1,
            initial_capacity_bytes,
            working_buffer_bytes,
            one_gb - 1
        ),
        0
    );
    assert_eq!(
        prompt_read_ahead_mlx_buffer_cache_headroom_bytes(
            1,
            initial_capacity_bytes,
            working_buffer_bytes,
            one_gb
        ),
        working_buffer_bytes
    );
    let tight_capacity_bytes = 8_u64 << 30;
    assert_eq!(
        prompt_read_ahead_mlx_buffer_cache_headroom_bytes(
            1,
            tight_capacity_bytes,
            working_buffer_bytes,
            one_gb
        ),
        tight_capacity_bytes / 8
    );
}

#[test]
fn should_size_layer_major_group_workspace_budget_by_residency_and_ledger_headroom() {
    let gib: u64 = 1 << 30;
    let shape = ModelMemoryShape {
        core_weight_bytes: 3 * gib,
        streamable_weight_bytes: 18 * gib,
        reading_prompt_stream_slot_bytes: gib,
        writing_reply_stream_slot_bytes: gib / 8,
    };
    let mut streamed_governor = MemoryGovernor::new(16 * gib, shape).expect("governor opens");
    let _ = streamed_governor.record_probe(
        LedgerPhase::ReadingPrompt {
            span_token_count: 4_096,
        },
        gib,
    );
    let _ = streamed_governor.start_request(
        LedgerPhase::ReadingPrompt {
            span_token_count: 4_096,
        },
        2 * gib,
    );
    let streamed_accounts = streamed_governor.accounts();
    assert_eq!(streamed_accounts.unassigned_bytes, 0);
    assert!(streamed_accounts.kept_weight_capacity_bytes > 0);
    assert_eq!(
        layer_major_group_workspace_budget_bytes(false, streamed_accounts),
        streamed_accounts.kept_weight_capacity_bytes / 8
    );
    assert_eq!(
        layer_major_group_workspace_budget_bytes(true, streamed_accounts),
        0
    );
    let roomy_accounts = LedgerAccounts {
        unassigned_bytes: 8 * gib,
        kept_weight_capacity_bytes: 18 * gib,
        ..streamed_accounts
    };
    assert_eq!(
        layer_major_group_workspace_budget_bytes(false, roomy_accounts),
        2 * gib
    );
    assert_eq!(
        layer_major_group_workspace_budget_bytes(true, roomy_accounts),
        512 << 20
    );
    let modest_resident_accounts = LedgerAccounts {
        unassigned_bytes: 256 << 20,
        ..streamed_accounts
    };
    assert_eq!(
        layer_major_group_workspace_budget_bytes(true, modest_resident_accounts),
        256 << 20
    );
    let floor_accounts = LedgerAccounts {
        unassigned_bytes: 0,
        kept_weight_capacity_bytes: 0,
        ..streamed_accounts
    };
    assert_eq!(
        layer_major_group_workspace_budget_bytes(false, floor_accounts),
        0
    );
}
