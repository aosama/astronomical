//! Beside-source coverage for the pure slot-planning unit of the warm-table
//! insert: the free-first, eviction-fill plan assembly. The growth and write
//! paths run under the serial engine lane against real arrays.

use super::super::decode_astro_expert_cache_policy::DecodeExpertSlotState;
use super::{assemble_planned_slots, rank_and_cap_candidate_victims};

#[test]
fn should_fill_the_plan_from_free_slots_in_order() {
    let planned_slots = assemble_planned_slots(&[3, 1, 7], &[], 2);

    assert_eq!(planned_slots, vec![3, 1]);
}

#[test]
fn should_fill_the_plan_to_the_exact_count_from_eviction_candidates() {
    // One free slot plus two victims seat three experts; the third victim
    // stays unplanned.
    let planned_slots = assemble_planned_slots(&[5], &[9, 2, 6], 3);

    assert_eq!(planned_slots, vec![5, 9, 2]);
}

#[test]
fn should_plan_nothing_for_an_empty_incoming_set() {
    let planned_slots = assemble_planned_slots(&[5, 9], &[2, 6], 0);

    assert!(planned_slots.is_empty());
}

/// Slot states whose experts were last read at `last_read_epochs`, each with
/// one read, so by epoch 10,000 every score has decayed to nothing and only
/// the last read tells them apart.
fn decayed_slot_states(last_read_epochs: &[u64]) -> Vec<DecodeExpertSlotState> {
    let mut slot_states = Vec::new();
    for &last_read_epoch in last_read_epochs {
        let mut slot_state = DecodeExpertSlotState::default();
        slot_state.record_decode_reuse(last_read_epoch);
        slot_states.push(slot_state);
    }
    slot_states
}

#[test]
fn should_cap_the_victims_after_ranking_them_not_before() {
    // Slots 0 and 1 were read most recently; 2 and 3 longest ago. A cap of
    // two must keep 3 and 2, whatever their slot numbers.
    let slot_states = decayed_slot_states(&[90, 80, 20, 10]);
    let mut evictable_slots = vec![0, 1, 2, 3];

    rank_and_cap_candidate_victims(&mut evictable_slots, &slot_states, 10_000, 1, 2);

    assert_eq!(evictable_slots, vec![3, 2]);
}

#[test]
fn should_keep_every_victim_under_a_cap_larger_than_their_count() {
    let slot_states = decayed_slot_states(&[5, 1]);
    let mut evictable_slots = vec![0, 1];

    rank_and_cap_candidate_victims(&mut evictable_slots, &slot_states, 10_000, 1, 8);

    assert_eq!(evictable_slots, vec![1, 0]);
}

#[test]
fn should_keep_no_victim_under_a_cap_of_zero() {
    let slot_states = decayed_slot_states(&[5, 1]);
    let mut evictable_slots = vec![0, 1];

    rank_and_cap_candidate_victims(&mut evictable_slots, &slot_states, 10_000, 1, 0);

    assert!(evictable_slots.is_empty());
}

fn synthetic_slot_table(
    runtime: &runtime_integration::MlxRuntime,
    slot_count: usize,
    per_expert_payload_bytes: u64,
) -> super::super::ExpertSlotTable<super::super::test_expert_page::TestExpertPage> {
    let weights = super::super::test_expert_page::TestExpertPage::filled(runtime, slot_count, 4);
    super::super::ExpertSlotTable {
        weights,
        expert_id_by_slot: (0..slot_count).map(Some).collect(),
        slot_by_expert_id: (0..slot_count).map(|slot| (slot, slot)).collect(),
        read_count_by_slot: vec![0; slot_count],
        decode_policy_by_slot: vec![DecodeExpertSlotState::default(); slot_count],
        occupied_slot_count: slot_count,
        per_expert_payload_bytes,
        payload_bytes: per_expert_payload_bytes * slot_count as u64,
        full_padded_payload_bytes: per_expert_payload_bytes * slot_count as u64,
        decode_step_row_count: 1,
    }
}

#[test]
#[serial_test::file_serial]
fn should_plan_decode_lookup_growth_up_to_affordable_budget_cap() {
    let runtime = super::super::astro_expert_cache_tests::test_runtime();
    let table = synthetic_slot_table(&runtime, 16, 1_000);
    // Doubling wants 32 slots (+16), warm cap is 64, remaining budget affords +10 slots (>= 8).
    let planned_growth = super::planned_decode_lookup_table_growth(&table, 20_000, 30_000, 64, 4)
        .expect("affordable partial growth of 10 slots should be planned");
    assert_eq!(planned_growth.target_slot_count, 26);
    assert_eq!(planned_growth.estimated_payload_bytes, 10_000);
}

#[test]
#[serial_test::file_serial]
fn should_skip_tiny_partial_growth_sliver_for_established_table_but_allow_bootstrap() {
    let runtime = super::super::astro_expert_cache_tests::test_runtime();
    // Established 16-slot table with only 5 affordable slots (< 8) and desired 32: skip copy churn.
    let established_table = synthetic_slot_table(&runtime, 16, 1_000);
    assert!(
        super::planned_decode_lookup_table_growth(&established_table, 20_000, 25_000, 64, 4)
            .is_none()
    );
    // Boundary: reaching the warm target (+5 slots hits warm_slot_count = 21) is allowed.
    let exact_warm_cap =
        super::planned_decode_lookup_table_growth(&established_table, 20_000, 25_000, 21, 4)
            .expect("growth reaching warm cap should be planned");
    assert_eq!(exact_warm_cap.target_slot_count, 21);
    // Boundary: bootstrapping a tiny table (< 8 slots) is allowed even with < 8 new slots.
    let tiny_table = synthetic_slot_table(&runtime, 4, 1_000);
    let bootstrap_growth =
        super::planned_decode_lookup_table_growth(&tiny_table, 20_000, 23_000, 64, 4)
            .expect("bootstrapping a tiny table should be allowed");
    assert_eq!(bootstrap_growth.target_slot_count, 7);
}

#[test]
#[serial_test::file_serial]
fn should_refuse_decode_lookup_growth_when_budget_or_warm_cap_leaves_no_room() {
    let runtime = super::super::astro_expert_cache_tests::test_runtime();
    let table = synthetic_slot_table(&runtime, 16, 1_000);
    assert!(super::planned_decode_lookup_table_growth(&table, 20_000, 20_500, 64, 4).is_none());
    assert!(super::planned_decode_lookup_table_growth(&table, 20_000, 50_000, 16, 4).is_none());
    assert!(super::planned_decode_lookup_table_growth(&table, 20_000, 50_000, 0, 4).is_none());
}
