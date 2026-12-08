use super::{SparseKvBlockKey, SparseKvPoolError, SparseKvPoolIndex, deduplicate_selected_blocks};

#[test]
fn should_reject_zero_capacity_stale_generations_ragged_rows_and_oversized_working_sets() {
    assert_eq!(
        SparseKvPoolIndex::new(0).unwrap_err(),
        SparseKvPoolError::ZeroPoolCapacity
    );

    let mut pool = SparseKvPoolIndex::new(4).expect("valid capacity");
    let generation = pool.allocate_request_generation();
    assert!(pool.invalidate_request_generation(generation));
    assert!(!pool.invalidate_request_generation(generation));

    let stale_err = pool
        .access_layer_step(generation, 0, &[&[1, 2]], &[])
        .expect_err("invalidated generation must be rejected");
    assert_eq!(
        stale_err,
        SparseKvPoolError::InactiveRequestGeneration {
            request_generation: generation,
        }
    );

    let active_generation = pool.allocate_request_generation();
    let ragged_err = pool
        .access_layer_step(active_generation, 0, &[&[1, 2], &[3]], &[])
        .expect_err("ragged query rows must be rejected");
    assert_eq!(
        ragged_err,
        SparseKvPoolError::RaggedQueryRows {
            row_index: 1,
            actual_len: 1,
            expected_len: 2,
        }
    );

    let oversized_err = pool
        .access_layer_step(active_generation, 0, &[&[1, 2, 3, 4]], &[5])
        .expect_err("working set larger than pool capacity must be rejected");
    assert_eq!(
        oversized_err,
        SparseKvPoolError::WorkingSetExceedsPoolCapacity {
            required_slots: 5,
            pool_capacity_slots: 4,
        }
    );
}

#[test]
fn should_deduplicate_draft_rows_and_handle_exact_capacity_zero_and_full_miss_boundaries() {
    let dedup = deduplicate_selected_blocks(&[&[10, 20, 30], &[20, 30, 40], &[10, 20, 40]]);
    assert_eq!(dedup.unique_block_ids, vec![10, 20, 30, 40]);
    assert_eq!(dedup.raw_selection_count, 9);
    assert_eq!(dedup.deduplicated_selection_count, 5);

    let mut pool = SparseKvPoolIndex::new(4).expect("exact working-set capacity");
    let generation = pool.allocate_request_generation();

    // 100% miss on first access filling exact capacity = 4 slots across 3 draft rows.
    let first = pool
        .access_layer_step(
            generation,
            2,
            &[&[10, 20, 30], &[20, 30, 40], &[10, 20, 40]],
            &[],
        )
        .expect("exact capacity step succeeds");
    assert_eq!(first.misses.len(), 4);
    assert_eq!(first.unique_hit_count, 0);
    assert_eq!(first.deduplicated_selection_count, 5);
    assert_eq!(first.query_row_count, 3);
    assert_eq!(first.kept_blocks_per_row, 3);
    assert_eq!(first.physical_slot_table.len(), 9);
    // Block 20 appears in row 0 col 1, row 1 col 0, and row 2 col 1 -> same physical slot.
    assert_eq!(first.physical_slot_table[1], first.physical_slot_table[3]);
    assert_eq!(first.physical_slot_table[1], first.physical_slot_table[7]);

    // 0% miss when repeating the exact same blocks.
    let second = pool
        .access_layer_step(generation, 2, &[&[10, 20, 30], &[20, 30, 40]], &[])
        .expect("100% hit step succeeds");
    assert!(second.misses.is_empty());
    assert_eq!(second.unique_hit_count, 4);
    assert_eq!(
        second.physical_slot_table[0..3],
        first.physical_slot_table[0..3]
    );
}

#[test]
fn should_reclaim_invalidated_request_slots_before_evicting_live_request_blocks() {
    let mut pool = SparseKvPoolIndex::new(4).expect("pool capacity 4");
    let finished_request = pool.allocate_request_generation();
    let live_request = pool.allocate_request_generation();

    pool.access_layer_step(finished_request, 0, &[&[1, 2]], &[])
        .unwrap();
    pool.access_layer_step(live_request, 0, &[&[10, 11]], &[])
        .unwrap();
    // Touch finished_request blocks so they sit at MRU ahead of live_request.
    pool.access_layer_step(finished_request, 0, &[&[1, 2]], &[])
        .unwrap();
    assert!(pool.invalidate_request_generation(finished_request));

    // New misses for live_request must reclaim finished_request's invalidated slots
    // instead of evicting live_request's blocks 10 and 11.
    let planned = pool
        .access_layer_step(live_request, 0, &[&[12, 13]], &[])
        .unwrap();
    assert_eq!(planned.misses.len(), 2);
    assert!(
        pool.lookup_resident_slot(SparseKvBlockKey {
            request_generation: live_request,
            layer_index: 0,
            block_id: 10,
        })
        .is_some()
    );
    assert!(
        pool.lookup_resident_slot(SparseKvBlockKey {
            request_generation: live_request,
            layer_index: 0,
            block_id: 11,
        })
        .is_some()
    );
    assert_eq!(pool.stats().invalidated_reclaim_count, 2);
    assert_eq!(pool.stats().eviction_count, 0);
}

#[test]
fn should_cut_worst_layer_misses_under_global_cross_layer_pooling_versus_per_layer_partition() {
    // Simulate 4 sparse layers with 3x hot/cold skew:
    // Layer 0 has a 24-block hot working set; layers 1..3 each have only 4 hot blocks.
    // Total hot blocks = 24 + 12 = 36 blocks, fitting cleanly inside a 40-slot global pool,
    // whereas an equal per-layer partition (10 slots/layer) thrashes Layer 0 on every step.
    let total_slots = 40_usize;
    let layer_count = 4_u16;
    let slots_per_layer = total_slots / usize::from(layer_count);

    let mut global_pool = SparseKvPoolIndex::new(total_slots).unwrap();
    let global_gen = global_pool.allocate_request_generation();
    let mut per_layer_pools: Vec<(SparseKvPoolIndex, u64)> = (0..layer_count)
        .map(|_| {
            let mut layer_pool = SparseKvPoolIndex::new(slots_per_layer).unwrap();
            let layer_gen = layer_pool.allocate_request_generation();
            (layer_pool, layer_gen)
        })
        .collect();

    let mut global_misses_by_layer = [0_usize; 4];
    let mut partition_misses_by_layer = [0_usize; 4];
    for step_index in 0..40_u32 {
        // Layer 0 rotates through 24 hot blocks (6 blocks per step).
        let busy_base = (step_index * 6) % 24;
        let busy_blocks: Vec<u32> = (0..6).map(|offset| (busy_base + offset) % 24).collect();
        let quiet_blocks = [0_u32, 1, 2, 3];

        let global_busy = global_pool
            .access_layer_step(global_gen, 0, &[&busy_blocks], &[])
            .unwrap();
        let (busy_layer_pool, busy_layer_gen) = &mut per_layer_pools[0];
        let part_busy = busy_layer_pool
            .access_layer_step(*busy_layer_gen, 0, &[&busy_blocks], &[])
            .unwrap();
        if step_index >= 8 {
            global_misses_by_layer[0] += global_busy.misses.len();
            partition_misses_by_layer[0] += part_busy.misses.len();
        }
        for layer_index in 1..layer_count {
            let g_step = global_pool
                .access_layer_step(global_gen, layer_index, &[&quiet_blocks], &[])
                .unwrap();
            let (layer_pool, layer_gen) = &mut per_layer_pools[usize::from(layer_index)];
            let p_step = layer_pool
                .access_layer_step(*layer_gen, layer_index, &[&quiet_blocks], &[])
                .unwrap();
            if step_index >= 8 {
                global_misses_by_layer[usize::from(layer_index)] += g_step.misses.len();
                partition_misses_by_layer[usize::from(layer_index)] += p_step.misses.len();
            }
        }
    }

    let global_worst_layer = global_misses_by_layer.into_iter().max().unwrap_or(0);
    let partition_worst_layer = partition_misses_by_layer.into_iter().max().unwrap_or(0);
    assert_eq!(
        global_worst_layer, 0,
        "global pool holds entire 36-block skewed working set"
    );
    assert!(
        partition_worst_layer >= 150,
        "equal per-layer partition thrashes the busy layer ({partition_worst_layer} misses)"
    );
}

#[cfg(feature = "direct-mlx")]
mod direct_mlx_slab_tests {
    use mlx_bridge::MlxDtype;
    use runtime_integration::{MlxMemoryLimits, MlxRuntime, RetainedEvaluatedArray};
    use serial_test::file_serial;

    use super::super::{
        ColdBlockFetch, SparseKvBlockKey, SparseKvPoolError, SparseKvPoolSlabs, SparseKvSlabLayout,
    };

    fn test_runtime() -> MlxRuntime {
        let limits =
            MlxMemoryLimits::new(1_073_741_824, 128 * 1_048_576).expect("valid MLX limits");
        MlxRuntime::initialize(limits).expect("MLX runtime initializes")
    }

    #[test]
    #[file_serial]
    fn should_hydrate_sparse_kv_pool_slabs_in_place_with_exact_bytes() {
        let runtime = test_runtime();
        let layout = SparseKvSlabLayout::SeparateKeyValue {
            kv_heads: 2,
            tokens_per_block: 4,
            head_dim: 64,
            dtype: MlxDtype::BFloat16,
        };
        let mut slabs = SparseKvPoolSlabs::allocate(&runtime, 8, layout).expect("allocate slabs");
        let block_bytes = layout.block_payload_bytes().unwrap();
        assert_eq!(block_bytes, 2 * 2 * 4 * 64 * 2);
        assert_eq!(slabs.payload_byte_count(), (8 * block_bytes) as u64);

        let key_block = runtime
            .astype(
                &runtime
                    .array_from_f32(&vec![1.25_f32; 2 * 4 * 64], &[1, 2, 4, 64])
                    .unwrap(),
                MlxDtype::BFloat16,
            )
            .unwrap();
        let value_block = runtime
            .astype(
                &runtime
                    .array_from_f32(&vec![-0.75_f32; 2 * 4 * 64], &[1, 2, 4, 64])
                    .unwrap(),
                MlxDtype::BFloat16,
            )
            .unwrap();
        let extracted =
            SparseKvPoolSlabs::extract_separate_kv_block_bytes(&runtime, &key_block, &value_block)
                .expect("extract block bytes");
        assert_eq!(extracted.len(), block_bytes);

        let fetch = ColdBlockFetch {
            block_key: SparseKvBlockKey {
                request_generation: 1,
                layer_index: 3,
                block_id: 42,
            },
            physical_slot_id: 5,
        };
        slabs
            .install_completed_misses(&runtime, &[fetch], &[extracted.as_slice()])
            .expect("in-place hydration succeeds");

        let key_pool_bytes = RetainedEvaluatedArray::retain_from(slabs.key_pool()).unwrap();
        let value_pool_bytes =
            RetainedEvaluatedArray::retain_from(slabs.value_pool().unwrap()).unwrap();
        let half = block_bytes / 2;
        assert_eq!(
            &key_pool_bytes.as_bytes()[5 * half..6 * half],
            &extracted[..half]
        );
        assert_eq!(
            &value_pool_bytes.as_bytes()[5 * half..6 * half],
            &extracted[half..]
        );

        let bad_slot = ColdBlockFetch {
            block_key: fetch.block_key,
            physical_slot_id: 8,
        };
        let err = slabs
            .install_completed_misses(&runtime, &[bad_slot], &[extracted.as_slice()])
            .expect_err("out-of-bounds slot must fail");
        assert_eq!(
            err,
            SparseKvPoolError::SlotOutOfBounds {
                physical_slot_id: 8,
                pool_capacity_slots: 8,
            }
        );
    }
}
