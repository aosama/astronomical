//! Direct-MLX contracts of a route looked up through a layer's table: every
//! assignment gets the slot of its expert, a missing expert is read into the
//! table first, and a route that would need a larger table is refused with
//! the table as it was.

use crate::qwen3_5_text::expert_streaming::LayerSlotStorageFiller;
use serial_test::file_serial;

use super::direct_fetch_tests::{
    cache_holding_experts_zero_and_one, expected_words_for, words_held_for,
};
use super::*;
use crate::qwen3_5_text::expert_streaming::ExpertSlotStorageFiller;
use crate::qwen3_5_text::expert_streaming::expert_slot_storage_fill_tests::{
    FileLayout, layer_plan, test_runtime, write_expert_file,
};
use engine_core::expert_paging::QuantizedExpertLayerPlan;
use runtime_integration::MlxRuntime;

/// A four-expert file on disk, its layer plan, and a filler that reads it.
struct ExpertStorage {
    runtime: MlxRuntime,
    plan: QuantizedExpertLayerPlan,
    filler: ExpertSlotStorageFiller,
    /// Kept so the file outlives the reads.
    expert_file: tempfile::NamedTempFile,
}

fn expert_storage() -> ExpertStorage {
    let expert_file = write_expert_file(FileLayout::RecordsTogether);
    let plan = layer_plan(FileLayout::RecordsTogether, expert_file.path());
    ExpertStorage {
        runtime: test_runtime(),
        filler: ExpertSlotStorageFiller::open(std::slice::from_ref(&plan))
            .expect("the filler opens"),
        plan,
        expert_file,
    }
}

fn assignments(expert_ids: &[u32]) -> Vec<[u8; 4]> {
    let mut expert_assignments = Vec::with_capacity(expert_ids.len());
    for expert_id in expert_ids {
        expert_assignments.push(expert_id.to_ne_bytes());
    }
    expert_assignments
}

fn slots_written(table_slots: &[[u8; 4]]) -> Vec<u32> {
    let mut slots = Vec::with_capacity(table_slots.len());
    for table_slot in table_slots {
        slots.push(u32::from_ne_bytes(*table_slot));
    }
    slots
}

fn layer_filler<'a>(
    filler: &'a ExpertSlotStorageFiller,
    plan: &'a QuantizedExpertLayerPlan,
) -> LayerSlotStorageFiller<'a> {
    LayerSlotStorageFiller {
        slot_filler: filler,
        layer_plan: plan,
    }
}

fn assert_hits_eviction_and_block_dedup(
    runtime: &MlxRuntime,
    plan: &QuantizedExpertLayerPlan,
    filler: &ExpertSlotStorageFiller,
) {
    let mut hit_cache = cache_holding_experts_zero_and_one(runtime, 2);
    let mut hit_slots = vec![[0xFF_u8; 4]; 3];
    let hit = hit_cache
        .read_route_through_table(
            runtime,
            0,
            plan.expert_capacity,
            &assignments(&[1, 0, 1]),
            2,
            &layer_filler(filler, plan),
            &mut hit_slots,
        )
        .unwrap()
        .unwrap();
    let hit_written = slots_written(&hit_slots);
    assert_eq!(hit_written[0], hit_written[2]);
    assert_ne!(hit_written[0], hit_written[1]);
    assert_eq!(
        (hit.retained_expert_count, hit.missing_expert_count),
        (2, 0)
    );
    assert!(hit.table_fetch_report.is_none());

    let mut evict_cache = cache_holding_experts_zero_and_one(runtime, 2);
    let mut evict_slots = vec![[0xFF_u8; 4]; 3];
    let evicted = evict_cache
        .read_route_through_table(
            runtime,
            0,
            plan.expert_capacity,
            &assignments(&[0, 3, 0]),
            2,
            &layer_filler(filler, plan),
            &mut evict_slots,
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        (evicted.retained_expert_count, evicted.missing_expert_count),
        (1, 1)
    );
    assert_eq!(evicted.table_fetch_report.unwrap().storage_read_count, 1);
    for expert_id in [0, 3] {
        assert_eq!(
            words_held_for(&evict_cache, expert_id),
            expected_words_for(expert_id)
        );
    }

    let mut block_cache = cache_holding_experts_zero_and_one(runtime, 4);
    assert!(
        block_cache
            .grow_table_ahead_of_lookups(runtime, 0, 4, 4)
            .unwrap()
    );
    let mut block_slots = vec![[0xFF_u8; 4]; 4];
    let block = block_cache
        .read_route_through_table(
            runtime,
            0,
            plan.expert_capacity,
            &assignments(&[0, 3, 3, 2]),
            4,
            &layer_filler(filler, plan),
            &mut block_slots,
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        (block.retained_expert_count, block.missing_expert_count),
        (1, 2)
    );
    let block_written = slots_written(&block_slots);
    assert_eq!(block_written[1], block_written[2]);
    for expert_id in [0, 2, 3] {
        assert_eq!(
            words_held_for(&block_cache, expert_id),
            expected_words_for(expert_id)
        );
    }
}

fn assert_table_would_grow_and_empty_refusals(
    runtime: &MlxRuntime,
    plan: &QuantizedExpertLayerPlan,
    filler: &ExpertSlotStorageFiller,
) {
    let mut would_grow_cache = cache_holding_experts_zero_and_one(runtime, 4);
    let mut two_slots = vec![[0xFF_u8; 4]; 2];
    assert_eq!(
        would_grow_cache
            .read_route_through_table(
                runtime,
                0,
                plan.expert_capacity,
                &assignments(&[0, 3]),
                4,
                &layer_filler(filler, plan),
                &mut two_slots,
            )
            .unwrap()
            .err(),
        Some(TableRefusal::WouldGrow)
    );
    assert_eq!(
        would_grow_cache
            .routed_expert_coverage(0, &[0, 1, 3])
            .retained_expert_ids,
        vec![0, 1]
    );

    let mut empty_cache = <AstroExpertCache>::new(1);
    empty_cache.set_capacity(1024 * 1024 * 1024);
    let mut one_slot = vec![[0xFF_u8; 4]; 1];
    assert_eq!(
        empty_cache
            .read_route_through_table(
                runtime,
                0,
                plan.expert_capacity,
                &assignments(&[3]),
                2,
                &layer_filler(filler, plan),
                &mut one_slot,
            )
            .unwrap()
            .err(),
        Some(TableRefusal::TableUnavailable)
    );
}

fn assert_table_capacity_refusals_and_read_failure(
    runtime: &MlxRuntime,
    plan: &QuantizedExpertLayerPlan,
    filler: &ExpertSlotStorageFiller,
) {
    let mut small_cache = cache_holding_experts_zero_and_one(runtime, 2);
    let mut three_slots = vec![[0xFF_u8; 4]; 3];
    let mut one_slot = vec![[0xFF_u8; 4]; 1];
    assert_eq!(
        small_cache
            .read_route_through_table(
                runtime,
                0,
                plan.expert_capacity,
                &assignments(&[0, 1, 3]),
                2,
                &layer_filler(filler, plan),
                &mut three_slots,
            )
            .unwrap()
            .err(),
        Some(TableRefusal::CannotSeatEveryExpert)
    );
    assert_eq!(
        small_cache
            .read_route_through_table(
                runtime,
                0,
                plan.expert_capacity,
                &assignments(&[0, 1]),
                2,
                &layer_filler(filler, plan),
                &mut one_slot,
            )
            .unwrap()
            .err(),
        Some(TableRefusal::TableUnavailable)
    );

    let mut fail_cache = cache_holding_experts_zero_and_one(runtime, 2);
    let mut two_slots = vec![[0xFF_u8; 4]; 2];
    assert!(
        fail_cache
            .read_route_through_table(
                runtime,
                0,
                plan.expert_capacity,
                &assignments(&[0, 9]),
                2,
                &layer_filler(filler, plan),
                &mut two_slots,
            )
            .is_err()
    );
    assert_eq!(
        fail_cache
            .routed_expert_coverage(0, &[0, 9])
            .missing_expert_ids,
        vec![9]
    );
    assert_eq!(words_held_for(&fail_cache, 0), expected_words_for(0));
}

fn assert_pre_lookup_table_growth(
    runtime: &MlxRuntime,
    plan: &QuantizedExpertLayerPlan,
    filler: &ExpertSlotStorageFiller,
) {
    let mut grown_cache = cache_holding_experts_zero_and_one(runtime, 4);
    assert_eq!(grown_cache.table_slot_count(0), Some(2));
    assert_eq!(grown_cache.partly_held_table(0, 4).unwrap().slot_count, 2);
    assert!(
        grown_cache
            .grow_table_ahead_of_lookups(runtime, 0, 4, 2)
            .unwrap()
    );
    assert_eq!(grown_cache.table_slot_count(0), Some(4));
    assert_eq!(grown_cache.table_slot_count(1), None);
    assert!(grown_cache.partly_held_table(0, 2).is_none());
    assert!(
        !grown_cache
            .grow_table_ahead_of_lookups(runtime, 0, 4, 2)
            .unwrap()
    );
    let mut slots = vec![[0xFF_u8; 4]; 2];
    let served = grown_cache
        .read_route_through_table(
            runtime,
            0,
            plan.expert_capacity,
            &assignments(&[0, 3]),
            4,
            &layer_filler(filler, plan),
            &mut slots,
        )
        .unwrap()
        .unwrap();
    assert_eq!(served.missing_expert_count, 1);

    let mut at_limit = cache_holding_experts_zero_and_one(runtime, 2);
    assert!(
        !at_limit
            .grow_table_ahead_of_lookups(runtime, 0, 2, 2)
            .unwrap()
    );
    let mut empty = <AstroExpertCache>::new(1);
    empty.set_capacity(1024 * 1024 * 1024);
    assert!(!empty.grow_table_ahead_of_lookups(runtime, 0, 4, 2).unwrap());
    let mut at_ceiling = cache_holding_experts_zero_and_one(runtime, 4);
    let filled_bytes = at_ceiling.statistics().resident_payload_byte_count;
    at_ceiling.set_capacity(filled_bytes);
    assert!(
        !at_ceiling
            .grow_table_ahead_of_lookups(runtime, 0, 4, 2)
            .unwrap()
    );
}

fn assert_partial_budget_growth_and_batch_extend(
    runtime: &MlxRuntime,
    plan: &QuantizedExpertLayerPlan,
    filler: &ExpertSlotStorageFiller,
) {
    use engine_core::expert_paging::ExpertSlotPage as _;

    let mut slots = vec![[0xFF_u8; 4]; 2];
    let mut partial_budget = cache_holding_experts_zero_and_one(runtime, 4);
    let two_slot_bytes = partial_budget.statistics().resident_payload_byte_count;
    partial_budget.set_capacity(two_slot_bytes + two_slot_bytes / 2);
    assert!(
        partial_budget
            .grow_table_ahead_of_lookups(runtime, 0, 4, 4)
            .unwrap()
    );
    assert_eq!(partial_budget.table_slot_count(0), Some(3));
    assert!(
        partial_budget
            .read_route_through_table(
                runtime,
                0,
                plan.expert_capacity,
                &assignments(&[2, 3]),
                4,
                &layer_filler(filler, plan),
                &mut slots,
            )
            .unwrap()
            .is_ok()
    );

    let mut batch_cache = cache_holding_experts_zero_and_one(runtime, 4);
    let outcomes = batch_cache.grow_tables_ahead_of_lookups_batch(runtime, &[(0, 4)], 2);
    assert!(outcomes[0].1.as_ref().copied().unwrap_or(false));
    let page = batch_cache.occupied_table_weights()[0];
    assert_eq!(
        page.extend_table_slots(runtime, 4)
            .unwrap()
            .gate_projection
            .as_quantized()
            .unwrap()
            .packed_weight
            .shape()[0],
        4
    );
    assert!(page.extend_table_slots(runtime, 2).is_err());
}

#[test]
#[file_serial]
fn should_serve_routes_through_tables_grow_ahead_of_lookups_and_refuse_invalid_routes() {
    let ExpertStorage {
        runtime,
        plan,
        filler,
        expert_file: _expert_file,
    } = expert_storage();
    assert_hits_eviction_and_block_dedup(&runtime, &plan, &filler);
    assert_table_would_grow_and_empty_refusals(&runtime, &plan, &filler);
    assert_table_capacity_refusals_and_read_failure(&runtime, &plan, &filler);
    assert_pre_lookup_table_growth(&runtime, &plan, &filler);
    assert_partial_budget_growth_and_batch_extend(&runtime, &plan, &filler);
}
