//! Unit tests for the plan that gives back the least-read experts across
//! every layer when the astro expert cache's capacity falls.

use super::super::astro_expert_cache_tests::{
    EXPERT_CAPACITY, STREAMED_PER_EXPERT_PAYLOAD_BYTES, WARM_SLOT_COUNT,
    streamed_weights_for_expert_count, test_runtime,
};
use super::super::decode_surplus_trim::plan_decode_surplus_trim;
use super::{
    HeldSlotDemand, LayerTrim, TableTrimView, effective_rebalance_slack_slots,
    plan_hot_expert_trim, rebuild_fits_within,
};
use crate::astro_expert_cache::test_expert_page::TestAstroExpertCache;

const SLOT_BYTES: u64 = 100;

fn table_view(slot_count: usize, read_count_by_held_slot: &[(usize, u64)]) -> TableTrimView {
    let mut held_slot_demand = Vec::new();
    for &(slot, read_count) in read_count_by_held_slot {
        held_slot_demand.push(HeldSlotDemand {
            slot,
            decode_demand_count: 0,
            prefill_demand_count: 0,
            read_count,
        });
    }
    TableTrimView {
        slot_bytes: SLOT_BYTES,
        slot_count,
        held_slot_demand,
    }
}

#[test]
fn should_keep_every_layer_hot_experts_instead_of_dropping_whole_layers() {
    // Two complete layers whose least-read experts total 200 bytes: the trim
    // takes one expert from each, not the whole of either layer.
    let table_views = vec![
        Some(table_view(3, &[(0, 9), (1, 1), (2, 7)])),
        Some(table_view(3, &[(0, 2), (1, 8), (2, 6)])),
    ];

    let layer_trims = plan_hot_expert_trim(&table_views, 2 * SLOT_BYTES);

    assert_eq!(
        layer_trims,
        vec![
            LayerTrim::KeepSlots(vec![0, 2]),
            LayerTrim::KeepSlots(vec![1, 2])
        ]
    );
}

#[test]
fn should_give_back_unused_slots_before_any_held_expert() {
    let table_views = vec![
        Some(table_view(4, &[(0, 1), (1, 1)])),
        Some(table_view(2, &[(0, 0), (1, 0)])),
    ];

    let layer_trims = plan_hot_expert_trim(&table_views, 2 * SLOT_BYTES);

    assert_eq!(
        layer_trims,
        vec![LayerTrim::KeepSlots(vec![0, 1]), LayerTrim::Unchanged]
    );
}

#[test]
fn should_drop_a_layer_only_when_all_its_experts_are_the_least_read() {
    let table_views = vec![
        Some(table_view(2, &[(0, 1), (1, 1)])),
        Some(table_view(2, &[(0, 50), (1, 60)])),
    ];

    let layer_trims = plan_hot_expert_trim(&table_views, 2 * SLOT_BYTES);

    assert_eq!(layer_trims, vec![LayerTrim::Drop, LayerTrim::Unchanged]);
}

#[test]
fn should_rank_reply_demand_above_the_reads_a_whole_prompt_layer_collected() {
    // Layer 0 was seated whole by the prompt: many reads, no reply demand.
    // Layer 1 holds the two experts the reply keeps routing to.
    let mut prompt_seated_layer = table_view(2, &[(0, 500), (1, 400)]);
    let mut reply_hot_layer = table_view(2, &[(0, 1), (1, 1)]);
    reply_hot_layer.held_slot_demand[0].decode_demand_count = 8;
    reply_hot_layer.held_slot_demand[1].decode_demand_count = 6;
    prompt_seated_layer.held_slot_demand[1].prefill_demand_count = 900;

    let layer_trims = plan_hot_expert_trim(
        &[Some(prompt_seated_layer), Some(reply_hot_layer)],
        SLOT_BYTES,
    );

    // Among the experts no reply token uses, the prompt's own demand keeps
    // slot 1 and gives back slot 0.
    assert_eq!(
        layer_trims,
        vec![LayerTrim::KeepSlots(vec![1]), LayerTrim::Unchanged]
    );
}

#[test]
fn should_rebuild_a_table_that_fits_beside_the_old_one_exactly() {
    assert!(rebuild_fits_within(900, 100, 1_000));
    assert!(rebuild_fits_within(100, 200, 1_000));
}

#[test]
fn should_drop_instead_of_rebuilding_a_table_that_would_cross_the_limit() {
    assert!(!rebuild_fits_within(901, 100, 1_000));
    assert!(!rebuild_fits_within(u64::MAX, 1, u64::MAX));
}

#[test]
fn should_scale_rebalance_slack_with_table_size_above_minimum_floor() {
    // Small tables keep the minimum floor (12 / 6 = 2 < 4).
    assert_eq!(effective_rebalance_slack_slots(0, 4), 4);
    assert_eq!(effective_rebalance_slack_slots(12, 4), 4);
    // Boundary at 24 slots: 24 / 6 == 4; at 30 slots proportional slack (5) wins.
    assert_eq!(effective_rebalance_slack_slots(24, 4), 4);
    assert_eq!(effective_rebalance_slack_slots(30, 4), 5);
    // Large 180-slot warm table gets 30 slots (16.7%) slack.
    assert_eq!(effective_rebalance_slack_slots(180, 4), 30);
}

#[test]
fn should_change_nothing_when_nothing_has_to_be_released() {
    let table_views = vec![Some(table_view(2, &[(0, 1), (1, 1)])), None];

    let layer_trims = plan_hot_expert_trim(&table_views, 0);

    assert_eq!(
        layer_trims,
        vec![LayerTrim::Unchanged, LayerTrim::Unchanged]
    );
}

#[test]
fn should_release_at_least_the_bytes_asked_for_even_inside_one_slot() {
    // A single byte still costs a whole slot: the table cannot free less.
    let table_views = vec![Some(table_view(2, &[(0, 3), (1, 5)]))];

    let layer_trims = plan_hot_expert_trim(&table_views, 1);

    assert_eq!(layer_trims, vec![LayerTrim::KeepSlots(vec![1])]);
}

#[test]
fn should_drop_every_table_when_more_is_asked_than_every_table_holds() {
    let table_views = vec![
        Some(table_view(2, &[(0, 3), (1, 5)])),
        None,
        Some(table_view(1, &[(0, 9)])),
    ];

    let layer_trims = plan_hot_expert_trim(&table_views, 100 * SLOT_BYTES);

    assert_eq!(
        layer_trims,
        vec![LayerTrim::Drop, LayerTrim::Unchanged, LayerTrim::Drop]
    );
}

#[test]
fn should_leave_layers_without_a_table_unchanged() {
    let table_views = vec![None, None];

    let layer_trims = plan_hot_expert_trim(&table_views, 5 * SLOT_BYTES);

    assert_eq!(
        layer_trims,
        vec![LayerTrim::Unchanged, LayerTrim::Unchanged]
    );
}

/// Two layers of four experts each, with experts 1 and 2 of layer 0 and 5
/// and 6 of layer 1 read far more often than the rest.
fn astro_expert_cache_with_two_warm_layers(
    runtime: &runtime_integration::MlxRuntime,
) -> TestAstroExpertCache {
    let mut astro_expert_cache = TestAstroExpertCache::new(2);
    astro_expert_cache.set_capacity(1024 * 1024 * 1024);
    for (layer_index, routed_expert_ids) in [(0, vec![1, 2, 3, 4]), (1, vec![5, 6, 7, 8])] {
        let streamed_weights = streamed_weights_for_expert_count(runtime, routed_expert_ids.len());
        astro_expert_cache
            .queue_pending_routed_expert_insert(
                layer_index,
                &routed_expert_ids,
                &streamed_weights,
                WARM_SLOT_COUNT,
            )
            .expect("the warm insert should queue");
        astro_expert_cache
            .flush_pending_inserts(runtime)
            .expect("the warm insert should flush");
    }
    for _ in 0..5 {
        astro_expert_cache.record_routed_reads(0, &[1, 2]);
        astro_expert_cache.record_routed_reads(1, &[5, 6]);
    }
    astro_expert_cache
}

fn sum_of_table_bytes(astro_expert_cache: &TestAstroExpertCache) -> u64 {
    let mut table_bytes = 0_u64;
    for table in astro_expert_cache.tables_by_layer.iter().flatten() {
        table_bytes = table_bytes.saturating_add(table.full_padded_payload_bytes);
    }
    table_bytes
}

#[test]
fn should_plan_decode_surplus_trim_from_widest_tables_preserving_floor() {
    let table_views = vec![
        Some(table_view(
            6,
            &[(0, 9), (1, 1), (2, 8), (3, 2), (4, 7), (5, 3)],
        )),
        Some(table_view(4, &[(0, 6), (1, 5), (2, 1), (3, 4)])),
        Some(table_view(2, &[(0, 5), (1, 4)])),
    ];
    assert!(plan_decode_surplus_trim(&table_views, 0, 2).is_empty());
    assert!(plan_decode_surplus_trim(&table_views, 2 * SLOT_BYTES, 6).is_empty());

    let single_wave_candidates = plan_decode_surplus_trim(&table_views, 2 * SLOT_BYTES, 2);
    assert_eq!(single_wave_candidates.len(), 1);
    assert_eq!(single_wave_candidates[0].layer_index, 0);
    assert_eq!(single_wave_candidates[0].kept_slots, vec![0, 2, 4, 5]);

    let deep_candidates = plan_decode_surplus_trim(&table_views, 6 * SLOT_BYTES, 2);
    assert_eq!(deep_candidates.len(), 2);
    assert_eq!(deep_candidates[0].kept_slots, vec![0, 2]);
    assert_eq!(deep_candidates[1].kept_slots, vec![0, 1]);
}

fn assert_capacity_lowering_keeps_hot_experts_and_drops_at_zero(
    runtime: &runtime_integration::MlxRuntime,
) {
    let mut astro_expert_cache = astro_expert_cache_with_two_warm_layers(runtime);
    let current_bytes = astro_expert_cache.statistics().resident_payload_byte_count;
    let unchanged = astro_expert_cache.set_capacity_keeping_hot_experts(runtime, current_bytes);
    assert_eq!(unchanged.released_payload_bytes(), 0);
    assert_eq!(
        (
            astro_expert_cache.occupied_slot_count(0),
            astro_expert_cache.occupied_slot_count(1)
        ),
        (4, 4)
    );

    let lowered_bytes = 4 * STREAMED_PER_EXPERT_PAYLOAD_BYTES;
    let reclamation = astro_expert_cache.set_capacity_keeping_hot_experts(runtime, lowered_bytes);
    assert!(reclamation.released_payload_bytes() > 0);
    for (layer_index, hot_ids, cold_ids) in [(0, [1, 2], [3, 4]), (1, [5, 6], [7, 8])] {
        assert_eq!(
            astro_expert_cache
                .routed_expert_coverage(layer_index, &hot_ids)
                .retained_expert_ids,
            hot_ids.to_vec()
        );
        assert_eq!(
            astro_expert_cache
                .routed_expert_coverage(layer_index, &cold_ids)
                .missing_expert_ids,
            cold_ids.to_vec()
        );
        assert_eq!(astro_expert_cache.occupied_slot_count(layer_index), 2);
    }
    let (_, kept_map) = astro_expert_cache
        .full_coverage_table(0, &[1, 2], EXPERT_CAPACITY)
        .unwrap();
    assert_eq!(kept_map.held_expert_ids, vec![1, 2]);
    assert!(
        astro_expert_cache
            .full_coverage_table(0, &[3], EXPERT_CAPACITY)
            .is_none()
    );
    let resident_bytes = astro_expert_cache.statistics().resident_payload_byte_count;
    assert!(
        resident_bytes <= lowered_bytes
            && resident_bytes == sum_of_table_bytes(&astro_expert_cache)
    );

    astro_expert_cache.set_capacity_keeping_hot_experts(runtime, 0);
    assert_eq!(
        astro_expert_cache.statistics().resident_payload_byte_count,
        0
    );
    assert_eq!(
        (
            astro_expert_cache.occupied_slot_count(0),
            astro_expert_cache.occupied_slot_count(1)
        ),
        (0, 0)
    );
}

fn assert_rebalance_and_decode_table_preservation(runtime: &runtime_integration::MlxRuntime) {
    let mut astro_expert_cache = astro_expert_cache_with_two_warm_layers(runtime);
    assert_eq!(
        astro_expert_cache.trim_layers_exceeding_slot_targets(runtime, &[0, 3, 2], 1),
        0
    );
    assert_eq!(
        astro_expert_cache.trim_layers_exceeding_slot_targets(runtime, &[2, 3], 1),
        1
    );
    assert_eq!(
        (
            astro_expert_cache.occupied_slot_count(0),
            astro_expert_cache.occupied_slot_count(1)
        ),
        (2, 4)
    );
    assert_eq!(
        astro_expert_cache
            .routed_expert_coverage(0, &[1, 2])
            .retained_expert_ids,
        vec![1, 2]
    );
    assert_eq!(
        astro_expert_cache
            .routed_expert_coverage(0, &[3, 4])
            .missing_expert_ids,
        vec![3, 4]
    );

    let mut handoff_cache = TestAstroExpertCache::new(3);
    handoff_cache.set_capacity(12 * STREAMED_PER_EXPERT_PAYLOAD_BYTES);
    for (layer_index, routed_ids) in [(0, vec![1, 2, 3, 4]), (1, vec![5, 6, 7, 8])] {
        let weights = streamed_weights_for_expert_count(runtime, routed_ids.len());
        handoff_cache
            .queue_pending_routed_expert_insert(layer_index, &routed_ids, &weights, WARM_SLOT_COUNT)
            .unwrap();
        handoff_cache.flush_pending_inserts(runtime).unwrap();
    }
    handoff_cache.record_routed_reads(0, &[1, 2]);
    handoff_cache.record_routed_reads(1, &[5, 6]);
    handoff_cache.set_capacity(9 * STREAMED_PER_EXPERT_PAYLOAD_BYTES);
    assert_eq!(
        handoff_cache.trim_layers_exceeding_slot_targets(runtime, &[3, 3, 3], 1),
        2
    );
    assert_eq!(
        (
            handoff_cache.occupied_slot_count(0),
            handoff_cache.occupied_slot_count(1)
        ),
        (3, 3)
    );

    let reclamation = handoff_cache.set_capacity_preserving_decode_tables(
        runtime,
        5 * STREAMED_PER_EXPERT_PAYLOAD_BYTES,
        2,
    );
    assert!(reclamation.released_payload_bytes() > 0);
    assert!(handoff_cache.occupied_slot_count(0) >= 2 && handoff_cache.occupied_slot_count(1) >= 2);
    assert_eq!(handoff_cache.statistics().eviction_count, 0);

    handoff_cache.set_capacity_preserving_decode_tables(runtime, 0, 2);
    assert_eq!(handoff_cache.statistics().resident_payload_byte_count, 0);
}

#[test]
#[serial_test::file_serial]
fn should_trim_hot_experts_rebalance_slot_targets_and_preserve_decode_tables_on_gpu() {
    let runtime = test_runtime();
    assert_capacity_lowering_keeps_hot_experts_and_drops_at_zero(&runtime);
    assert_rebalance_and_decode_table_preservation(&runtime);
}
