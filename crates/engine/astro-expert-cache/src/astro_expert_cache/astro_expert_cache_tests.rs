//! Direct-MLX unit tests for the retained expert astro expert cache: padded
//! warm-table creation, partial-hit serving, least-frequently-used eviction,
//! demand-coverage reporting, budget refusal, and warm-insert evidence scoping.

use crate::PersistedExpertUsage;
use crate::astro_expert_cache::test_expert_page::{TestAstroExpertCache, TestExpertPage};
use memory_policy::residency::RetainedExpertPageClass;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

pub(super) const WARM_SLOT_COUNT: usize = 8;
pub(super) const EXPERT_CAPACITY: usize = 16;
/// One expert of `streamed_weights`: 2x4 float32 arrays x 3 projections.
pub(super) const STREAMED_PER_EXPERT_PAYLOAD_BYTES: u64 = 48;

pub(super) fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the warm `astro_expert_cache` test memory limits should be valid"),
    )
    .expect("the direct MLX runtime should initialize")
}

/// Two-row native projections: the streamed routed-set shape.
fn streamed_weights(runtime: &MlxRuntime) -> TestExpertPage {
    streamed_weights_for_expert_count(runtime, 2)
}

/// Native projections sized to one routed set so expert rows match ids.
pub(super) fn streamed_weights_for_expert_count(
    runtime: &MlxRuntime,
    expert_count: usize,
) -> TestExpertPage {
    TestExpertPage::filled(runtime, expert_count, 4)
}

fn assert_warm_table_growth_lfu_eviction_and_budget_refusal(
    runtime: &MlxRuntime,
    weights: &TestExpertPage,
) {
    let mut astro_expert_cache = TestAstroExpertCache::new(1);
    astro_expert_cache.set_capacity(1024 * 1024 * 1024);
    astro_expert_cache
        .queue_pending_routed_expert_insert(0, &[7, 9], weights, WARM_SLOT_COUNT)
        .unwrap();
    assert_eq!(
        astro_expert_cache.flush_pending_inserts(runtime).unwrap(),
        2
    );
    let residencies = astro_expert_cache.topology_snapshot(EXPERT_CAPACITY);
    assert_eq!(
        residencies[0].class,
        RetainedExpertPageClass::ElasticRoutedExperts
    );
    assert_eq!(residencies[0].retained_expert_ids, vec![7, 9]);
    assert!(!astro_expert_cache.has_complete_layer(0, EXPERT_CAPACITY));
    let hit = astro_expert_cache
        .full_coverage_table(0, &[7, 9], EXPERT_CAPACITY)
        .unwrap();
    assert_eq!(
        (hit.1.slot_by_expert_id[7], hit.1.slot_by_expert_id[9]),
        (0, 1)
    );
    assert!(
        astro_expert_cache
            .full_coverage_table(0, &[7, 11], EXPERT_CAPACITY)
            .is_none()
    );
    astro_expert_cache
        .queue_pending_routed_expert_insert(0, &[11, 13], weights, WARM_SLOT_COUNT)
        .unwrap();
    assert_eq!(
        astro_expert_cache.flush_pending_inserts(runtime).unwrap(),
        2
    );
    assert_eq!(
        astro_expert_cache.topology_snapshot(EXPERT_CAPACITY)[0].retained_expert_ids,
        vec![7, 9, 11, 13]
    );

    let mut lfu_cache = TestAstroExpertCache::new(1);
    lfu_cache.set_capacity(1024 * 1024 * 1024);
    for routed_ids in [[1, 2], [3, 4], [5, 6], [7, 8]] {
        lfu_cache
            .queue_pending_routed_expert_insert(0, &routed_ids, weights, WARM_SLOT_COUNT)
            .unwrap();
        lfu_cache.flush_pending_inserts(runtime).unwrap();
    }
    for _ in 0..3 {
        lfu_cache.record_routed_reads(0, &[1, 2]);
    }
    lfu_cache
        .queue_pending_routed_expert_insert(0, &[9, 10], weights, WARM_SLOT_COUNT)
        .unwrap();
    lfu_cache.flush_pending_inserts(runtime).unwrap();
    let retained = &lfu_cache.topology_snapshot(EXPERT_CAPACITY)[0].retained_expert_ids;
    assert!(
        retained.contains(&1)
            && retained.contains(&2)
            && retained.contains(&9)
            && retained.contains(&10)
    );
    assert!(!retained.contains(&3) && !retained.contains(&4));

    let mut refused_cache = TestAstroExpertCache::new(1);
    refused_cache.set_capacity(1);
    refused_cache
        .queue_pending_routed_expert_insert(0, &[7, 9], weights, WARM_SLOT_COUNT)
        .unwrap();
    assert_eq!(refused_cache.flush_pending_inserts(runtime).unwrap(), 0);
    assert!(refused_cache.topology_snapshot(EXPERT_CAPACITY).is_empty());
}

fn assert_demand_weights_seeded_history_and_warm_insert_counts(
    runtime: &MlxRuntime,
    weights: &TestExpertPage,
) {
    let mut demand_cache = TestAstroExpertCache::new(2);
    demand_cache.set_capacity(1024 * 1024 * 1024);
    for (layer_index, expert_ids) in [(0, &[7, 9][..]), (1, &[3, 5][..])] {
        demand_cache
            .queue_pending_routed_expert_insert(layer_index, expert_ids, weights, WARM_SLOT_COUNT)
            .unwrap();
    }
    demand_cache.flush_pending_inserts(runtime).unwrap();
    demand_cache.record_expert_demand(0, EXPERT_CAPACITY, &[7, 7, 7, 7, 7]);
    demand_cache.set_prefill_demand_assignment_weight(2);
    demand_cache.record_expert_demand(1, EXPERT_CAPACITY, &[3, 3, 3]);
    assert_eq!(
        demand_cache.topology_snapshot(EXPERT_CAPACITY)[0].covered_weighted_demand,
        5
    );
    assert_eq!(
        demand_cache.topology_snapshot(EXPERT_CAPACITY)[1].covered_weighted_demand,
        6
    );
    demand_cache.set_prefill_demand_assignment_weight(0);
    demand_cache.record_expert_demand(1, EXPERT_CAPACITY, &[3]);
    assert_eq!(
        demand_cache.topology_snapshot(EXPERT_CAPACITY)[1].covered_weighted_demand,
        7
    );
    demand_cache.begin_prefill_demand_window();
    demand_cache.record_expert_demand(0, EXPERT_CAPACITY, &[7]);
    assert_eq!(
        demand_cache.topology_snapshot(EXPERT_CAPACITY)[0].covered_weighted_demand,
        1
    );

    let mut count_cache = TestAstroExpertCache::new(1);
    count_cache.set_capacity(1024 * 1024 * 1024);
    count_cache
        .insert_streamed_experts(runtime, 0, &[0, 1, 2, 3, 4, 5, 6, 7], weights, &[], 0)
        .unwrap();
    assert_eq!(count_cache.warm_expert_insert_count, 0);
    count_cache
        .queue_pending_routed_expert_insert(0, &[9, 11], weights, WARM_SLOT_COUNT)
        .unwrap();
    count_cache.flush_pending_inserts(runtime).unwrap();
    assert_eq!(count_cache.warm_expert_insert_count, 2);

    let mut seeded_cache = TestAstroExpertCache::new(1);
    seeded_cache.set_capacity(1024 * 1024 * 1024);
    seeded_cache.seed_expert_demand_history(PersistedExpertUsage {
        prefill_demand_counts_by_layer: vec![Vec::new()],
        decode_demand_counts_by_layer: vec![vec![0, 0, 0, 0, 9, 7]],
    });
    seeded_cache
        .queue_pending_routed_expert_insert(0, &[4, 5], weights, WARM_SLOT_COUNT)
        .unwrap();
    seeded_cache.flush_pending_inserts(runtime).unwrap();
    seeded_cache.record_expert_demand(0, EXPERT_CAPACITY, &[4]);
    assert_eq!(
        seeded_cache.topology_snapshot(EXPERT_CAPACITY)[0].covered_weighted_demand,
        17
    );
}

const HOT_SET_EXPERT_COUNT: usize = 2;
const SIBLING_LAYER_COUNT: usize = 3;

fn warm_two_tokens(
    astro_expert_cache: &mut TestAstroExpertCache,
    runtime: &MlxRuntime,
    weights: &TestExpertPage,
    layer_index: usize,
) {
    for ids in [&[7_usize, 9][..], &[11, 13][..]] {
        astro_expert_cache
            .queue_pending_routed_expert_insert(layer_index, ids, weights, WARM_SLOT_COUNT)
            .unwrap();
        assert_eq!(
            astro_expert_cache.flush_pending_inserts(runtime).unwrap(),
            HOT_SET_EXPERT_COUNT as u64
        );
    }
}

fn assert_sibling_headroom_and_growth_refused_eviction(
    runtime: &MlxRuntime,
    weights: &TestExpertPage,
) {
    let mut probe = TestAstroExpertCache::new(1);
    probe.set_capacity(u64::MAX >> 1);
    warm_two_tokens(&mut probe, runtime, weights, 0);
    let grown_bytes = probe.statistics().resident_payload_byte_count;
    let ceiling_bytes = 2 * grown_bytes + grown_bytes / 2;

    let mut sibling_cache = TestAstroExpertCache::new(SIBLING_LAYER_COUNT);
    sibling_cache.set_capacity(ceiling_bytes);
    warm_two_tokens(&mut sibling_cache, runtime, weights, 0);
    warm_two_tokens(&mut sibling_cache, runtime, weights, 1);
    sibling_cache
        .queue_pending_routed_expert_insert(2, &[7, 9], weights, WARM_SLOT_COUNT)
        .unwrap();
    assert_eq!(
        sibling_cache.flush_pending_inserts(runtime).unwrap(),
        HOT_SET_EXPERT_COUNT as u64
    );
    assert_eq!(
        sibling_cache.topology_snapshot(EXPERT_CAPACITY).len(),
        SIBLING_LAYER_COUNT
    );
    assert!(sibling_cache.statistics().resident_payload_byte_count <= ceiling_bytes);

    let mut fallback_cache = TestAstroExpertCache::new(1);
    fallback_cache.set_capacity(1024 * 1024 * 1024);
    for ids in [[1, 2], [3, 4]] {
        fallback_cache
            .queue_pending_routed_expert_insert(0, &ids, weights, WARM_SLOT_COUNT)
            .unwrap();
        fallback_cache.flush_pending_inserts(runtime).unwrap();
    }
    fallback_cache.set_capacity(fallback_cache.statistics().resident_payload_byte_count);
    for _ in 0..3 {
        fallback_cache.record_routed_reads(0, &[1, 2]);
    }
    fallback_cache
        .queue_pending_routed_expert_insert(0, &[5, 6], weights, WARM_SLOT_COUNT)
        .unwrap();
    assert_eq!(fallback_cache.flush_pending_inserts(runtime).unwrap(), 2);
    let retained = &fallback_cache.topology_snapshot(EXPERT_CAPACITY)[0].retained_expert_ids;
    assert!(
        retained.contains(&1)
            && retained.contains(&2)
            && retained.contains(&5)
            && retained.contains(&6)
    );
}

fn assert_complete_layer_adoption_ceiling_and_classification(
    runtime: &MlxRuntime,
    two_expert_weights: &TestExpertPage,
    complete_weights: &TestExpertPage,
) {
    let every_expert_id: Vec<usize> = (0..EXPERT_CAPACITY).collect();
    let complete_bytes =
        u64::try_from(EXPERT_CAPACITY).unwrap() * STREAMED_PER_EXPERT_PAYLOAD_BYTES;
    let composed_ceiling = 5 * complete_bytes;
    let mut ceiling_cache = TestAstroExpertCache::new(8);
    ceiling_cache.set_capacity(composed_ceiling);
    let mut seated_layers = Vec::new();
    for layer_index in 0..8 {
        if ceiling_cache
            .try_adopt_complete_layer(runtime, layer_index, &every_expert_id, complete_weights)
            .unwrap()
        {
            seated_layers.push(layer_index);
        }
    }
    assert_eq!(seated_layers, vec![0, 1, 2, 3, 4]);
    assert_eq!(
        ceiling_cache.statistics().resident_payload_byte_count,
        composed_ceiling
    );

    let mut class_cache = TestAstroExpertCache::new(2);
    class_cache.set_capacity(1024 * 1024 * 1024);
    class_cache
        .queue_pending_routed_expert_insert(0, &[7, 9], two_expert_weights, WARM_SLOT_COUNT)
        .unwrap();
    class_cache
        .queue_pending_routed_expert_insert(1, &every_expert_id, complete_weights, EXPERT_CAPACITY)
        .unwrap();
    class_cache.flush_pending_inserts(runtime).unwrap();
    let snap = class_cache.topology_snapshot(EXPERT_CAPACITY);
    assert_eq!(
        vec![
            (snap[0].layer_index, snap[0].class),
            (snap[1].layer_index, snap[1].class)
        ],
        vec![
            (0, RetainedExpertPageClass::ElasticRoutedExperts),
            (1, RetainedExpertPageClass::StableCompleteLayer),
        ]
    );
    assert!(class_cache.has_complete_layer(1, EXPERT_CAPACITY));
    assert!(
        class_cache
            .missing_route_expert_ids(1, &[3, 7, 12])
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        class_cache
            .full_coverage_table(1, &[3, 7, 12], EXPERT_CAPACITY)
            .unwrap()
            .1
            .held_expert_ids,
        every_expert_id
    );

    let mut refusing_cache = TestAstroExpertCache::new(1);
    refusing_cache.set_capacity(8);
    assert!(
        !refusing_cache
            .try_adopt_complete_layer(runtime, 0, &every_expert_id, complete_weights)
            .unwrap()
    );
    assert!(!refusing_cache.has_complete_layer(0, EXPERT_CAPACITY));
}

#[test]
#[file_serial]
fn should_manage_warm_tables_lfu_eviction_demand_weights_and_complete_layer_adoption() {
    let runtime = test_runtime();
    let two_expert_weights = streamed_weights(&runtime);
    let complete_weights = streamed_weights_for_expert_count(&runtime, EXPERT_CAPACITY);

    assert_warm_table_growth_lfu_eviction_and_budget_refusal(&runtime, &two_expert_weights);
    assert_demand_weights_seeded_history_and_warm_insert_counts(&runtime, &two_expert_weights);
    assert_sibling_headroom_and_growth_refused_eviction(&runtime, &two_expert_weights);
    assert_complete_layer_adoption_ceiling_and_classification(
        &runtime,
        &two_expert_weights,
        &complete_weights,
    );
}
