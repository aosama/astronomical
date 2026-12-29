use super::astro_expert_cache_tests::{
    EXPERT_CAPACITY, WARM_SLOT_COUNT, streamed_weights_for_expert_count, test_runtime,
};
use crate::astro_expert_cache::test_expert_page::TestAstroExpertCache;
use serial_test::file_serial;

#[test]
#[file_serial]
fn should_query_residency_demand_coverage_and_optimistic_lookups_across_seated_and_unseated_layers()
{
    let runtime = test_runtime();
    let mut astro_expert_cache = TestAstroExpertCache::new(2);
    astro_expert_cache.set_capacity(1024 * 1024 * 1024);
    let weights = streamed_weights_for_expert_count(&runtime, 2);
    astro_expert_cache
        .queue_pending_routed_expert_insert(0, &[7, 9], &weights, WARM_SLOT_COUNT)
        .expect("the warm insert should queue");
    astro_expert_cache
        .flush_pending_inserts(&runtime)
        .expect("the warm flush should succeed");

    // Unseated layer 1 reports None for table queries, zero occupancy, and no optimistic page.
    assert_eq!(astro_expert_cache.missing_route_expert_ids(1, &[3]), None);
    assert_eq!(
        astro_expert_cache.non_resident_expert_ids(1, EXPERT_CAPACITY),
        None
    );
    assert_eq!(astro_expert_cache.occupied_slot_count(1), 0);
    assert!(
        astro_expert_cache
            .optimistic_table(1, EXPERT_CAPACITY)
            .is_none()
    );

    // Seated partial layer 0 reports exact missing routes (normalized & deduplicated), read set, and occupancy.
    assert_eq!(
        astro_expert_cache.missing_route_expert_ids(0, &[7, 9]),
        Some(vec![])
    );
    assert_eq!(
        astro_expert_cache.missing_route_expert_ids(0, &[12, 7, 12]),
        Some(vec![12])
    );
    assert_eq!(
        astro_expert_cache
            .non_resident_expert_ids(0, EXPERT_CAPACITY)
            .expect("seated layer reports its read set"),
        (0..EXPERT_CAPACITY)
            .filter(|expert_id| ![7, 9].contains(expert_id))
            .collect::<Vec<_>>()
    );
    assert_eq!(astro_expert_cache.occupied_slot_count(0), 2);

    // Weighted demand coverage tracks only experts retained in the `astro_expert_cache`.
    assert_eq!(
        astro_expert_cache.topology_snapshot(EXPERT_CAPACITY)[0].covered_weighted_demand,
        0
    );
    astro_expert_cache.record_expert_demand(0, EXPERT_CAPACITY, &[7, 9, 9]);
    astro_expert_cache.record_expert_demand(0, EXPERT_CAPACITY, &[11]);
    assert_eq!(
        astro_expert_cache.topology_snapshot(EXPERT_CAPACITY)[0].covered_weighted_demand,
        3
    );

    // Optimistic lookup masks every missing expert while keeping fallback slot indices in bounds.
    let table_page = astro_expert_cache
        .optimistic_table(0, EXPERT_CAPACITY)
        .expect("a seated table provides an optimistic lookup");
    let missing_mask = table_page
        .missing_expert_mask
        .expect("a partial table can miss");
    assert_eq!(missing_mask.len(), EXPERT_CAPACITY);
    assert_eq!((missing_mask[7], missing_mask[9]), (0, 0));
    assert_eq!(
        missing_mask.iter().sum::<u32>() as usize,
        EXPERT_CAPACITY - 2
    );
    assert_eq!(table_page.slot_map.held_expert_ids, vec![7, 9]);
    let slot_count = u32::try_from(astro_expert_cache.occupied_slot_count(0)).expect("small table");
    assert!(table_page.slot_map.slot_by_expert_id[3] < slot_count.max(1));
    assert_ne!(
        table_page.slot_map.slot_by_expert_id[7],
        table_page.slot_map.slot_by_expert_id[9]
    );
}
