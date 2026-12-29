use memory_policy::ledger::LedgerPhase;

use super::super::governed_leases::prompt_read_ahead_mlx_buffer_cache_headroom_bytes;
use super::{larger_of_what_was_measured, ledger_phase_for};
use crate::model::prefill_complete_layer_prefetch::sparse_short_prompt_stream_slot_bytes;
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
    // Reserves 2x the routed union so missing + retained + assembled buffers fit concurrently.
    assert_eq!(
        sparse_short_prompt_stream_slot_bytes(10, 8, 256, geometry),
        Some(20 * geometry.largest_routed_expert_page_bytes)
    );
}

#[test]
fn should_use_full_two_slot_reserve_once_short_prompt_union_reaches_one_complete_layer() {
    let geometry = ornith_like_geometry();
    // 31 tokens stays just below one complete layer (31/32), so 2x transient
    // assembly stays below the two-layer reserve. At 32 tokens the routed union
    // reaches one full layer and 2x transient assembly matches the full reserve.
    assert_eq!(
        sparse_short_prompt_stream_slot_bytes(31, 8, 256, geometry),
        Some(62 * geometry.largest_routed_expert_page_bytes)
    );
    assert_eq!(
        sparse_short_prompt_stream_slot_bytes(32, 8, 256, geometry),
        None
    );
}

#[test]
fn should_gate_and_cap_prompt_read_ahead_mlx_buffer_cache_headroom_lease() {
    let one_gb = 1_u64 << 30;
    let working_buffer_bytes = 2_000_u64 << 20;
    let initial_capacity_bytes = 24_u64 << 30;
    // Negative: held-in-memory (zero stream slot), zero capacity, or layer < 1 GB.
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
    // Positive: giant layer >= 1 GB leases working buffers when within 1/8 capacity.
    assert_eq!(
        prompt_read_ahead_mlx_buffer_cache_headroom_bytes(
            1,
            initial_capacity_bytes,
            working_buffer_bytes,
            one_gb
        ),
        working_buffer_bytes
    );
    // Boundary: tight capacity clamps lease at 1/8 of initial astro_expert_cache capacity.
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

#[test]
fn should_decide_drafter_room_across_unlimited_fitting_and_floor_band_limits() {
    use super::super::memory_governance_helpers::drafter_room_decision_for_governed_limit;
    use crate::qwen3_5_core::draft_tree_decode::draft_round_target::DrafterRoomDecision;

    let base_floor_bytes = 4_484_842_240_u64;
    let drafter_load_bytes = 1_500_000_000_u64;
    let required_with_drafter = base_floor_bytes + drafter_load_bytes;

    // Boundary: unlimited runtime (limit_bytes == 0) always secures room.
    assert_eq!(
        drafter_room_decision_for_governed_limit(
            0,
            required_with_drafter,
            0,
            0,
            drafter_load_bytes
        ),
        DrafterRoomDecision::RoomSecured
    );

    // Positive: streamed ceiling above floor + drafter with zero shortfall secures room.
    assert_eq!(
        drafter_room_decision_for_governed_limit(
            required_with_drafter,
            required_with_drafter,
            0,
            0,
            drafter_load_bytes
        ),
        DrafterRoomDecision::RoomSecured
    );

    // Negative: ceiling between base catalog floor and floor + drafter declines drafter cleanly.
    let mid_band_limit = base_floor_bytes + 500_000_000;
    assert_eq!(
        drafter_room_decision_for_governed_limit(
            mid_band_limit,
            required_with_drafter,
            0,
            0,
            drafter_load_bytes
        ),
        DrafterRoomDecision::InsufficientRoom {
            free_bytes: 500_000_000,
            required_bytes: drafter_load_bytes,
        }
    );

    // Negative: writing-reply shortfall declines drafter even when raw ceiling clears the floor.
    assert_eq!(
        drafter_room_decision_for_governed_limit(
            required_with_drafter + 1_000_000,
            required_with_drafter,
            0,
            2_000_000_000,
            drafter_load_bytes
        ),
        DrafterRoomDecision::InsufficientRoom {
            free_bytes: 0,
            required_bytes: drafter_load_bytes,
        }
    );
}

#[test]
fn should_size_layer_major_group_workspace_budget_by_residency_and_ledger_headroom() {
    use super::super::governed_leases::layer_major_group_workspace_budget_bytes;
    use memory_policy::ledger::{LedgerAccounts, MemoryGovernor, ModelMemoryShape};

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

    // Positive: streamed prompt gets 1/8 of kept-weight capacity.
    assert_eq!(
        layer_major_group_workspace_budget_bytes(false, streamed_accounts),
        streamed_accounts.kept_weight_capacity_bytes / 8
    );

    // Negative / tight resident ceiling: when every streamable weight is
    // resident and `unassigned_bytes == 0`, resident weights are never displaced.
    assert_eq!(
        layer_major_group_workspace_budget_bytes(true, streamed_accounts),
        0
    );

    // Boundary & positive: large unassigned headroom caps at 2 GB when streamed
    // and at 512 MiB (from `unassigned_bytes` only) when resident (#3641).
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

    // Boundary: tight floor with zero unassigned and zero kept capacity gives 0.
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

#[test]
fn should_multiply_decoder_hidden_state_width_by_qwen4_residual_lanes() {
    use crate::model::layer_major_prefill_run::decoder_hidden_state_width;

    let qwen4_config = qwen_core::qwen4_exp_config_test_support::frozen_qwen4_35b_a3b_config();
    let lane_count = qwen4_config
        .qwen4_exp_architecture()
        .expect("qwen4 architecture")
        .residual_lane_count as usize;
    assert_eq!(lane_count, 4);
    assert_eq!(
        decoder_hidden_state_width(&qwen4_config),
        (qwen4_config.hidden_size() as usize) * 4
    );

    let single_stream_config = qwen_core::frozen_config_test_support::frozen_ornith_1_0_config();
    assert!(single_stream_config.qwen4_exp_architecture().is_none());
    assert_eq!(
        decoder_hidden_state_width(&single_stream_config),
        single_stream_config.hidden_size() as usize
    );
}
