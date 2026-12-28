use ipc_protocol::WorkerInMemoryPrefixAdoptionOutcome;
use memory_policy::parallel_slots::LONG_CONVERSATION_PROTECTION_THRESHOLD_TOKENS;

use super::request_state::RequestDecoderStateStack;
use super::retained_live_session::{LiveTurnCheckpointKind, RetainedLiveTurnSession};
use super::retained_live_session_pool::{
    RetainedLiveTurnSessionPool, RetainedSlotPlacement, decide_retained_slot_placement,
};

fn synthetic_retained_session(
    prefix_seed: u32,
    token_count: usize,
    payload_bytes: u64,
) -> RetainedLiveTurnSession {
    let committed_token_ids: Vec<u32> = (0..token_count)
        .map(|offset| prefix_seed.saturating_mul(100_000) + offset as u32 + 1)
        .collect();
    let decoder_state = RequestDecoderStateStack::empty_placeholder();
    let checkpoint = decoder_state
        .capture_turn_checkpoint(token_count)
        .expect("empty placeholder captures checkpoint")
        .expect("checkpoint should be present");
    RetainedLiveTurnSession {
        decoder_state,
        committed_token_ids,
        committed_block_causal_inputs: Vec::new(),
        durable_complete_block_keys: Vec::new(),
        checkpoints: vec![(LiveTurnCheckpointKind::DecodeEnd, checkpoint)],
        retained_payload_bytes: payload_bytes,
    }
}

#[test]
fn should_protect_long_conversation_on_slot_zero_against_short_side_requests() {
    let placement =
        decide_retained_slot_placement(2, Some(LONG_CONVERSATION_PROTECTION_THRESHOLD_TOKENS), 128);
    assert_eq!(
        placement,
        RetainedSlotPlacement::SecondaryPreservingSlotZero
    );

    let mut pool = RetainedLiveTurnSessionPool::new(2);
    // Turn 1: 4,096-token coding conversation lands in slot 0 and becomes protected.
    let coding_session = synthetic_retained_session(1, 4_096, 200_000_000);
    let coding_turn_2_prompt: Vec<u32> = coding_session
        .committed_token_ids
        .iter()
        .copied()
        .chain([999_991, 999_992])
        .collect();
    pool.retain(coding_session, None);
    assert_eq!(pool.protected_slot_zero_tokens(), Some(4_096));

    // Three unrelated 96-token title/helper calls arrive between Turn 1 and Turn 2.
    for helper_index in 2..=4_u32 {
        let helper_prompt: Vec<u32> = (0..96)
            .map(|offset| helper_index * 100_000 + offset + 1)
            .collect();
        let miss = pool.adopt_best_matching(&helper_prompt, &[], 0, 0, |_, _| true);
        assert!(matches!(
            miss,
            Err((WorkerInMemoryPrefixAdoptionOutcome::ChainMismatch, false))
        ));
        // Slot 0 MUST still be protected and untouched after the unmatched helper probe.
        assert_eq!(pool.protected_slot_zero_tokens(), Some(4_096));

        pool.retain(
            synthetic_retained_session(helper_index, 96, 8_000_000),
            None,
        );
        assert_eq!(pool.protected_slot_zero_tokens(), Some(4_096));
        assert_eq!(pool.retained_count(), 2);
    }

    // Turn 2 of the coding conversation arrives and adopts slot 0 in place!
    let adopted = pool
        .adopt_best_matching(&coding_turn_2_prompt, &[], 0, 0, |_, _| true)
        .expect("Turn 2 must still hit protected slot 0 after interleaved helper calls");
    assert!(adopted.was_slot_zero);
    assert_eq!(adopted.adopted_tokens, 4_096);
    // Secondary helper slot remains untouched when slot 0 is adopted.
    assert_eq!(pool.retained_count(), 1);
}

#[test]
fn should_evict_secondary_slots_before_protected_slot_zero_when_memory_tightens() {
    let mut pool = RetainedLiveTurnSessionPool::new(3);
    pool.retain(synthetic_retained_session(1, 3_000, 300), None);
    pool.retain(synthetic_retained_session(2, 100, 100), None);
    pool.retain(synthetic_retained_session(3, 120, 100), None);
    assert_eq!(pool.total_retained_payload_bytes(), 500);

    // Tightening budget to 350 bytes evicts secondary slots first, preserving slot 0.
    assert!(pool.evict_to_fit_budget(350));
    assert_eq!(pool.protected_slot_zero_tokens(), Some(3_000));
    assert_eq!(pool.total_retained_payload_bytes(), 300);

    // Tightening below slot 0 itself drops slot 0 cleanly.
    assert!(pool.evict_to_fit_budget(200));
    assert!(pool.is_empty());
}

#[test]
fn should_drop_unmatched_session_immediately_in_solo_one_slot_mode() {
    let mut solo_pool = RetainedLiveTurnSessionPool::new(1);
    solo_pool.retain(synthetic_retained_session(1, 4_096, 200), None);
    assert_eq!(solo_pool.protected_slot_zero_tokens(), None);

    let unrelated_prompt = vec![777_001, 777_002, 777_003];
    let miss = solo_pool.adopt_best_matching(&unrelated_prompt, &[], 0, 0, |_, _| true);
    assert!(matches!(
        miss,
        Err((WorkerInMemoryPrefixAdoptionOutcome::ChainMismatch, true))
    ));
    assert!(solo_pool.is_empty());
}

#[test]
fn should_allow_new_long_conversation_to_promote_to_slot_zero_and_demote_previous() {
    assert_eq!(
        decide_retained_slot_placement(
            2,
            Some(20_000),
            LONG_CONVERSATION_PROTECTION_THRESHOLD_TOKENS
        ),
        RetainedSlotPlacement::SlotZero
    );

    let mut pool = RetainedLiveTurnSessionPool::new(2);
    pool.retain(synthetic_retained_session(1, 4_096, 200), None);
    pool.retain(synthetic_retained_session(2, 5_000, 250), None);
    assert_eq!(pool.protected_slot_zero_tokens(), Some(5_000));
    assert_eq!(pool.retained_count(), 2);
}

#[test]
fn should_evict_stale_slot_zero_when_incoming_long_request_cannot_coexist() {
    let mut pool = RetainedLiveTurnSessionPool::new(4);
    let max_retained_budget_bytes = 9_730_000_000_u64;
    let slot_zero_bytes = 9_430_000_000_u64;
    let helper_bytes = 2_000_000_u64;
    pool.retain(
        synthetic_retained_session(1, 442_633, slot_zero_bytes),
        None,
    );

    // Positive: a short helper call leaves protected slot 0 untouched when both fit.
    assert!(!pool.evict_to_coexist_with_incoming(helper_bytes, max_retained_budget_bytes));
    assert_eq!(pool.protected_slot_zero_tokens(), Some(442_633));

    // Boundary: exact remaining budget keeps slot 0; one byte past evicts secondary first.
    let exact_remaining_bytes = max_retained_budget_bytes - slot_zero_bytes;
    assert!(!pool.evict_to_coexist_with_incoming(exact_remaining_bytes, max_retained_budget_bytes));
    pool.retain(synthetic_retained_session(2, 96, helper_bytes), None);
    assert!(pool.evict_to_coexist_with_incoming(exact_remaining_bytes, max_retained_budget_bytes));
    assert_eq!(pool.protected_slot_zero_tokens(), Some(442_633));
    assert_eq!(pool.retained_count(), 1);

    // Negative: an unmatched 443k conversation cannot coexist with 9.43 GB slot 0 -> evicts it.
    let unmatched_long_prompt_bytes = 9_460_000_000_u64;
    assert!(
        pool.evict_to_coexist_with_incoming(unmatched_long_prompt_bytes, max_retained_budget_bytes)
    );
    assert!(pool.is_empty());
}
