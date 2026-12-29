use crate::ledger::{LedgerPhase, MemoryGovernor, ModelMemoryShape};
use crate::parallel_slots::{
    DEFAULT_AUTO_MAXIMUM_PARALLEL_SLOTS, DEFAULT_SECONDARY_SLOT_CONTEXT_TOKENS,
    MAXIMUM_PARALLEL_SLOTS, MINIMUM_PARALLEL_SLOTS, MINIMUM_PER_SLOT_DECODER_STATE_BYTES,
    ParallelSlotBudgetInputs, estimate_per_slot_decoder_state_bytes, evaluate_parallel_slot_budget,
};

const GIBIBYTE: u64 = 1_073_741_824;

fn resident_model_shape() -> ModelMemoryShape {
    ModelMemoryShape {
        core_weight_bytes: 2 * GIBIBYTE,
        streamable_weight_bytes: 4 * GIBIBYTE,
        reading_prompt_stream_slot_bytes: 512 * 1_024 * 1_024,
        writing_reply_stream_slot_bytes: 128 * 1_024 * 1_024,
    }
}

fn streamed_moe_model_shape() -> ModelMemoryShape {
    ModelMemoryShape {
        core_weight_bytes: 4 * GIBIBYTE,
        streamable_weight_bytes: 20 * GIBIBYTE,
        reading_prompt_stream_slot_bytes: 2 * GIBIBYTE,
        writing_reply_stream_slot_bytes: 512 * 1_024 * 1_024,
    }
}

#[test]
fn should_keep_zero_overhead_solo_fast_path_when_explicitly_configured_to_one_slot() {
    let model_shape = resident_model_shape();
    let governor = MemoryGovernor::new(32 * GIBIBYTE, model_shape).expect("governor opens");
    let decision = evaluate_parallel_slot_budget(ParallelSlotBudgetInputs {
        requested_parallel_slots: Some(1),
        model_shape,
        writing_reply_accounts: governor.accounts_while(LedgerPhase::WritingReply, 0),
        per_slot_decoder_state_bytes: 256 * 1_024 * 1_024,
        minimum_astro_expert_cache_bytes: 0,
    });

    assert_eq!(decision.admitted_slots, MINIMUM_PARALLEL_SLOTS);
    assert!(!decision.clamped);
    assert_eq!(decision.clamp_reason, None);
}

#[test]
fn should_admit_multiple_slots_automatically_when_resident_headroom_is_ample() {
    let model_shape = resident_model_shape();
    let governor = MemoryGovernor::new(32 * GIBIBYTE, model_shape).expect("governor opens");
    let per_slot_bytes =
        estimate_per_slot_decoder_state_bytes(65_536, DEFAULT_SECONDARY_SLOT_CONTEXT_TOKENS);
    let decision = evaluate_parallel_slot_budget(ParallelSlotBudgetInputs {
        requested_parallel_slots: None,
        model_shape,
        writing_reply_accounts: governor.accounts_while(LedgerPhase::WritingReply, 0),
        per_slot_decoder_state_bytes: per_slot_bytes,
        minimum_astro_expert_cache_bytes: 0,
    });

    assert_eq!(decision.admitted_slots, DEFAULT_AUTO_MAXIMUM_PARALLEL_SLOTS);
    assert!(!decision.clamped);
    assert_eq!(decision.clamp_reason, None);
}

#[test]
fn should_admit_up_to_eight_slots_when_explicitly_requested_and_memory_fits() {
    let model_shape = resident_model_shape();
    let governor = MemoryGovernor::new(36 * GIBIBYTE, model_shape).expect("governor opens");
    let decision = evaluate_parallel_slot_budget(ParallelSlotBudgetInputs {
        requested_parallel_slots: Some(MAXIMUM_PARALLEL_SLOTS),
        model_shape,
        writing_reply_accounts: governor.accounts_while(LedgerPhase::WritingReply, 0),
        per_slot_decoder_state_bytes: 256 * 1_024 * 1_024,
        minimum_astro_expert_cache_bytes: 0,
    });

    assert_eq!(decision.admitted_slots, MAXIMUM_PARALLEL_SLOTS);
    assert!(!decision.clamped);
    assert_eq!(decision.clamp_reason, None);
}

#[test]
fn should_clamp_extra_slots_with_reason_when_streamed_astro_expert_cache_would_starve() {
    let model_shape = streamed_moe_model_shape();
    let mut governor = MemoryGovernor::new(12 * GIBIBYTE, model_shape).expect("governor opens");
    let _ = governor.complete_step(crate::ledger::MeasuredStep {
        phase: LedgerPhase::WritingReply,
        held_memory: crate::ledger::HeldMemory {
            kept_weight_bytes: 4 * GIBIBYTE,
            context_bytes: 0,
            stream_slot_bytes: 0,
            prefill_workspace_bytes: 0,
        },
        in_flight_weight_bytes: 0,
        active_bytes_before_step: 8 * GIBIBYTE,
        active_bytes_after_step: 8 * GIBIBYTE,
        peak_bytes_during_step: 8 * GIBIBYTE + 256 * 1_024 * 1_024,
    });
    let writing_reply_accounts = governor.accounts_while(LedgerPhase::WritingReply, 0);
    assert!(writing_reply_accounts.mlx_working_buffers_are_measured);
    // Demand almost the entire kept-weight capacity as the minimum expert-cache floor.
    let tight_floor = writing_reply_accounts
        .kept_weight_capacity_bytes
        .saturating_sub(32 * 1_024 * 1_024);

    let decision = evaluate_parallel_slot_budget(ParallelSlotBudgetInputs {
        requested_parallel_slots: Some(4),
        model_shape,
        writing_reply_accounts,
        per_slot_decoder_state_bytes: 256 * 1_024 * 1_024,
        minimum_astro_expert_cache_bytes: tight_floor,
    });

    assert_eq!(decision.admitted_slots, 1);
    assert!(decision.clamped);
    let reason = decision
        .clamp_reason
        .expect("clamping must report an exact reason");
    assert!(
        reason.contains("astro_expert_cache"),
        "expected astro_expert_cache in clamp reason, got: {reason}"
    );
}

#[test]
fn should_clamp_to_one_slot_on_memory_shortfall_and_enforce_per_slot_floor() {
    let model_shape = streamed_moe_model_shape();
    let governor = MemoryGovernor::new(2 * GIBIBYTE, model_shape).expect("governor opens");
    let decision = evaluate_parallel_slot_budget(ParallelSlotBudgetInputs {
        requested_parallel_slots: Some(4),
        model_shape,
        writing_reply_accounts: governor.accounts_while(LedgerPhase::WritingReply, 0),
        per_slot_decoder_state_bytes: 128 * 1_024 * 1_024,
        minimum_astro_expert_cache_bytes: 0,
    });

    assert_eq!(decision.admitted_slots, 1);
    assert!(decision.clamped);
    assert!(decision.clamp_reason.is_some());
    assert_eq!(
        estimate_per_slot_decoder_state_bytes(1, 10),
        MINIMUM_PER_SLOT_DECODER_STATE_BYTES
    );
}
