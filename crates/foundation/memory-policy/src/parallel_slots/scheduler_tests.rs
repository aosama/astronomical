use crate::parallel_slots::{
    MAXIMUM_COOPERATIVE_PREFILL_YIELDS, MultiSlotScheduler, ScheduledSlot, SlotExecutionMode,
    SlotPhase,
};

#[test]
fn should_transition_cleanly_between_solo_fast_path_multi_slot_and_back_to_solo() {
    let mut scheduler = MultiSlotScheduler::new(2);
    assert_eq!(scheduler.pick_next_slot(&[]), None);

    let solo_slot = [ScheduledSlot {
        slot_id: 1,
        phase: SlotPhase::Decoding,
    }];
    let solo_decision = scheduler
        .pick_next_slot(&solo_slot)
        .expect("solo slot schedules");
    assert_eq!(solo_decision.slot_id, 1);
    assert_eq!(
        solo_decision.execution_mode,
        SlotExecutionMode::SoloFastPath
    );

    let two_decoding = [
        ScheduledSlot {
            slot_id: 1,
            phase: SlotPhase::Decoding,
        },
        ScheduledSlot {
            slot_id: 2,
            phase: SlotPhase::Decoding,
        },
    ];
    let first_multi = scheduler
        .pick_next_slot(&two_decoding)
        .expect("first multi slot schedules");
    let second_multi = scheduler
        .pick_next_slot(&two_decoding)
        .expect("second multi slot schedules");
    assert_eq!(
        first_multi.execution_mode,
        SlotExecutionMode::MultiSlotDecode
    );
    assert_eq!(
        second_multi.execution_mode,
        SlotExecutionMode::MultiSlotDecode
    );
    assert_ne!(first_multi.slot_id, second_multi.slot_id);

    // Cancelling slot 2 transitions slot 1 cleanly back to solo fast path.
    scheduler.forget_slot(2);
    let back_to_solo = scheduler
        .pick_next_slot(&solo_slot)
        .expect("remaining slot returns to solo");
    assert_eq!(back_to_solo.slot_id, 1);
    assert_eq!(back_to_solo.execution_mode, SlotExecutionMode::SoloFastPath);
}

#[test]
fn should_interleave_bounded_decode_windows_between_prompt_prefill_chunks() {
    let mut scheduler = MultiSlotScheduler::new(2);
    let slots = [
        ScheduledSlot {
            slot_id: 10,
            phase: SlotPhase::Prefilling {
                remaining_prompt_tokens: 40_000,
                total_prompt_tokens: 40_000,
            },
        },
        ScheduledSlot {
            slot_id: 20,
            phase: SlotPhase::Decoding,
        },
    ];

    // Chunk 1 of long prefill runs first, arming 2 decode steps for slot 20.
    let tick_1 = scheduler.pick_next_slot(&slots).expect("tick 1");
    assert_eq!(tick_1.slot_id, 10);
    assert_eq!(tick_1.execution_mode, SlotExecutionMode::PrefillChunk);

    let tick_2 = scheduler.pick_next_slot(&slots).expect("tick 2");
    assert_eq!(tick_2.slot_id, 20);
    assert_eq!(
        tick_2.execution_mode,
        SlotExecutionMode::InterleavedDecodeDuringPrefill
    );

    let tick_3 = scheduler.pick_next_slot(&slots).expect("tick 3");
    assert_eq!(tick_3.slot_id, 20);
    assert_eq!(
        tick_3.execution_mode,
        SlotExecutionMode::InterleavedDecodeDuringPrefill
    );

    // Once the decode share completes, the long reader gets its next chunk.
    let tick_4 = scheduler.pick_next_slot(&slots).expect("tick 4");
    assert_eq!(tick_4.slot_id, 10);
    assert_eq!(tick_4.execution_mode, SlotExecutionMode::PrefillChunk);
}

#[test]
fn should_cooperatively_preempt_long_prefill_for_short_prompt_up_to_two_yields_only() {
    let mut scheduler = MultiSlotScheduler::new(1);
    let long_only = [ScheduledSlot {
        slot_id: 1,
        phase: SlotPhase::Prefilling {
            remaining_prompt_tokens: 40_000,
            total_prompt_tokens: 40_000,
        },
    }];
    assert_eq!(scheduler.pick_next_slot(&long_only).unwrap().slot_id, 1);

    // Yield 1: short 500-token prompt (< 50% of 40,000) preempts slot 1.
    let with_short_1 = [
        long_only[0],
        ScheduledSlot {
            slot_id: 2,
            phase: SlotPhase::Prefilling {
                remaining_prompt_tokens: 500,
                total_prompt_tokens: 500,
            },
        },
    ];
    let preempt_1 = scheduler.pick_next_slot(&with_short_1).unwrap();
    assert_eq!(preempt_1.slot_id, 2);
    assert_eq!(preempt_1.preempted_prefill_slot_id, Some(1));
    assert_eq!(scheduler.prefill_yield_count(1), 1);

    // Short 1 finishes; slot 1 resumes ownership.
    scheduler.forget_slot(2);
    assert_eq!(scheduler.pick_next_slot(&long_only).unwrap().slot_id, 1);

    // Yield 2: a second short prompt preempts slot 1.
    let with_short_2 = [
        long_only[0],
        ScheduledSlot {
            slot_id: 3,
            phase: SlotPhase::Prefilling {
                remaining_prompt_tokens: 400,
                total_prompt_tokens: 400,
            },
        },
    ];
    let preempt_2 = scheduler.pick_next_slot(&with_short_2).unwrap();
    assert_eq!(preempt_2.slot_id, 3);
    assert_eq!(preempt_2.preempted_prefill_slot_id, Some(1));
    assert_eq!(
        scheduler.prefill_yield_count(1),
        MAXIMUM_COOPERATIVE_PREFILL_YIELDS
    );

    // Short 2 finishes; slot 1 resumes and MUST NOT yield a 3rd time.
    scheduler.forget_slot(3);
    assert_eq!(scheduler.pick_next_slot(&long_only).unwrap().slot_id, 1);

    let with_short_3 = [
        long_only[0],
        ScheduledSlot {
            slot_id: 4,
            phase: SlotPhase::Prefilling {
                remaining_prompt_tokens: 200,
                total_prompt_tokens: 200,
            },
        },
    ];
    let no_third_yield = scheduler.pick_next_slot(&with_short_3).unwrap();
    assert_eq!(no_third_yield.slot_id, 1);
    assert_eq!(no_third_yield.preempted_prefill_slot_id, None);
    assert_eq!(
        scheduler.prefill_yield_count(1),
        MAXIMUM_COOPERATIVE_PREFILL_YIELDS
    );
}

#[test]
fn should_not_preempt_when_arriving_prompt_is_at_least_half_of_running_remaining_tokens() {
    let mut scheduler = MultiSlotScheduler::new(1);
    let long_only = [ScheduledSlot {
        slot_id: 1,
        phase: SlotPhase::Prefilling {
            remaining_prompt_tokens: 10_000,
            total_prompt_tokens: 10_000,
        },
    }];
    assert_eq!(scheduler.pick_next_slot(&long_only).unwrap().slot_id, 1);

    // Boundary: exactly 50% (5,000 of 10,000) does NOT preempt.
    let boundary_pair = [
        long_only[0],
        ScheduledSlot {
            slot_id: 2,
            phase: SlotPhase::Prefilling {
                remaining_prompt_tokens: 5_000,
                total_prompt_tokens: 5_000,
            },
        },
    ];
    let decision = scheduler.pick_next_slot(&boundary_pair).unwrap();
    assert_eq!(decision.slot_id, 1);
    assert_eq!(decision.preempted_prefill_slot_id, None);
    assert_eq!(scheduler.prefill_yield_count(1), 0);
}
