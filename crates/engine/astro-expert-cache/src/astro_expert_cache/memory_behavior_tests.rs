//! Memory-behavior tests for the retained astro expert cache: the accounting
//! invariants that survive growth and eviction cycles, and the MLX graph-pin
//! guarantees of the warm-table write paths.

use super::astro_expert_cache_tests::{
    EXPERT_CAPACITY, STREAMED_PER_EXPERT_PAYLOAD_BYTES, WARM_SLOT_COUNT,
    streamed_weights_for_expert_count, test_runtime,
};
use super::*;
use crate::astro_expert_cache::test_expert_page::{TestAstroExpertCache, TestExpertPage};
use engine_core::expert_paging::ExpertWeightPage;
// Both tests sample the process-global MLX allocator (active-memory bytes)
// and assert exact deltas with a tight slack. serial_test's lock does not
// fence unannotated tests, so serializing only these two is not enough:
// every MLX-allocating test in this binary must carry #[file_serial] for these
// samples to stay clean — freeing the others proved this by failing here.
// Serial in this crate guards global allocator accounting, not the
// real-model load rule.
use serial_test::file_serial;

/// Issue #955 invariant: after every flush, a table's real payload must equal
/// the per-expert geometry bytes times its slot-map occupancy. The second
/// identical ask validates this at plan time, so any accounting drift in
/// warming surfaces as a fatal paging error on the next request.
#[test]
#[file_serial]
fn should_keep_payload_accounting_exact_across_growth_and_eviction() {
    let runtime = test_runtime();
    let mut astro_expert_cache = TestAstroExpertCache::new(1);
    astro_expert_cache.set_capacity(1024 * 1024 * 1024);
    let routed_expert_set_by_token: [Vec<usize>; 8] = [
        vec![1, 2],
        vec![2, 3],
        vec![4, 5, 6],
        vec![1, 6],
        vec![7, 8, 9],
        vec![3, 9],
        vec![10, 11, 12, 13],
        vec![5, 13],
    ];
    for (token_index, routed_expert_ids) in routed_expert_set_by_token.iter().enumerate() {
        let weights = streamed_weights_for_expert_count(&runtime, routed_expert_ids.len());
        astro_expert_cache
            .queue_pending_routed_expert_insert(0, routed_expert_ids, &weights, WARM_SLOT_COUNT)
            .expect("the warm insert should queue");
        astro_expert_cache
            .flush_pending_inserts(&runtime)
            .unwrap_or_else(|error| panic!("token {token_index} warm flush failed: {error}"));
        let residencies = astro_expert_cache.topology_snapshot(EXPERT_CAPACITY);
        assert_eq!(residencies.len(), 1, "token {token_index}");
        assert_eq!(
            residencies[0].retained_expert_ids.len(),
            astro_expert_cache.statistics().entry_count,
            "token {token_index}"
        );
        let slot_map_expert_count = residencies[0].retained_expert_ids.len();
        assert_eq!(
            u64::try_from(slot_map_expert_count).unwrap_or(0) * STREAMED_PER_EXPERT_PAYLOAD_BYTES,
            residencies[0].payload_bytes,
            "token {token_index} drifted: {} map experts vs {} payload bytes",
            slot_map_expert_count,
            residencies[0].payload_bytes
        );
        // The `astro_expert_cache`-wide resident accounting must track every table's real
        // tensor bytes. A growth whose write-back is skipped on a later
        // early-return undercounts here and lets later admission overfill
        // the ceiling.
        let astro_expert_cache_wide_resident_payload_bytes =
            astro_expert_cache.statistics().resident_payload_byte_count;
        let sum_of_table_tensor_bytes = astro_expert_cache
            .tables_by_layer
            .iter()
            .flatten()
            .map(|table| table.full_padded_payload_bytes)
            .fold(0_u64, u64::saturating_add);
        assert_eq!(
            astro_expert_cache_wide_resident_payload_bytes, sum_of_table_tensor_bytes,
            "token {token_index} lost resident accounting: astro_expert_cache-wide {} vs tables {}",
            astro_expert_cache_wide_resident_payload_bytes, sum_of_table_tensor_bytes
        );
    }
}

/// Issue #955, growth transient: growing a table must not leave the retired
/// tensor or any fill source pinned in active memory. MLX retains an array's
/// graph inputs for its lifetime, so the growth copies and fills evaluate and
/// detach their results; the status-published memory decomposition closes
/// only when every active expert byte is claimed by the `astro_expert_cache`.
#[test]
#[file_serial]
fn should_not_leave_retired_or_source_tensors_active_after_growth() {
    let runtime = test_runtime();
    // Wide rows make each projection array tens of kilobytes, so a real pin
    // (a retired table or a fill source) towers over the CPU allocator's
    // per-array size-class rounding this suite-mode assertion must tolerate.
    let mut astro_expert_cache = TestAstroExpertCache::new(1);
    astro_expert_cache.set_capacity(1024 * 1024 * 1024);
    // Other suite tests share the process-global runtime; sample this test's
    // own baseline after settling the allocator so only its allocations count.
    // The stream sync is mandatory: a committed Metal command buffer captures
    // its source buffers until completion, so active memory only becomes
    // deterministic once the stream has drained.
    runtime
        .synchronize_gpu_stream_and_clear_mlx_buffer_cache()
        .unwrap();
    let active_bytes_before_any_table = u64::try_from(
        runtime
            .memory_snapshot()
            .expect("the memory snapshot should be available")
            .active_memory_bytes(),
    )
    .unwrap_or(0);
    {
        let weights = wide_streamed_native_weights(&runtime, 2);
        astro_expert_cache
            .queue_pending_routed_expert_insert(0, &[1, 2], &weights, WARM_SLOT_COUNT)
            .expect("the first warm insert should queue");
        astro_expert_cache
            .flush_pending_inserts(&runtime)
            .expect("the first warm flush should succeed");
        // This insert forces the table to grow 2 -> 4 slots.
        astro_expert_cache
            .queue_pending_routed_expert_insert(
                0,
                &[3, 4],
                &wide_streamed_native_weights(&runtime, 2),
                WARM_SLOT_COUNT,
            )
            .expect("the growth warm insert should queue");
        astro_expert_cache
            .flush_pending_inserts(&runtime)
            .expect("the growth warm flush should succeed");
        // Drop the test-owned page reference so the only live expert arrays
        // are the ones the `astro_expert_cache` claims.
    }
    // Drain the fill/growth command buffers so their captured source buffers
    // are released before the active-memory sample.
    runtime
        .synchronize_gpu_stream_and_clear_mlx_buffer_cache()
        .unwrap();

    let claimed_table_payload_bytes = astro_expert_cache.statistics().resident_payload_byte_count;
    let active_bytes_after_growth = u64::try_from(
        runtime
            .memory_snapshot()
            .expect("the memory snapshot should be available")
            .active_memory_bytes(),
    )
    .unwrap_or(0);
    // One wide page is ~48 KB and the grown table ~96 KB, so a single pinned
    // source or stranded retired tensor dwarfs the 16 KB slack granted for
    // the CPU allocator's per-array size-class rounding.
    assert!(
        active_bytes_after_growth
            <= active_bytes_before_any_table + claimed_table_payload_bytes + 16 * 1024,
        "active memory kept unclaimed expert bytes after growth: before={} after={} claimed={}",
        active_bytes_before_any_table,
        active_bytes_after_growth,
        claimed_table_payload_bytes
    );
}

/// Wide native-BF16 streamed weights whose three projections carry distinct
/// constant fills, so each expert page pin is attributable to its projection.
fn wide_streamed_native_weights(runtime: &MlxRuntime, expert_count: usize) -> TestExpertPage {
    TestExpertPage::filled(runtime, expert_count, 2048)
}

#[test]
fn should_forget_the_reads_made_while_the_model_loaded() {
    let mut astro_expert_cache = TestAstroExpertCache::new(2);
    astro_expert_cache.record_disk_load(512, 2);
    astro_expert_cache.forget_disk_loads_made_while_loading();
    let statistics = astro_expert_cache.statistics();
    assert_eq!(statistics.disk_page_load_count, 0);
    assert_eq!(statistics.disk_batch_load_count, 0);

    // Reads made afterwards count from zero.
    astro_expert_cache.record_disk_load(256, 1);
    let statistics = astro_expert_cache.statistics();
    assert_eq!(statistics.disk_page_load_count, 256);
    assert_eq!(statistics.disk_batch_load_count, 1);
}

#[test]
fn should_leave_an_astro_expert_cache_that_read_nothing_at_zero_reads() {
    let mut astro_expert_cache = TestAstroExpertCache::new(1);
    astro_expert_cache.forget_disk_loads_made_while_loading();
    assert_eq!(astro_expert_cache.statistics().disk_page_load_count, 0);
}

#[test]
#[serial_test::file_serial]
fn should_evict_cheaper_table_before_expensive_table_on_equal_occupancy() {
    let runtime = test_runtime();
    let mut astro_expert_cache = TestAstroExpertCache::new(2);
    astro_expert_cache.set_capacity(1024 * 1024 * 1024);
    // Layer 0 is expensive (wide 2048 elements/expert), layer 1 is cheaper (512 elements/expert),
    // both holding exactly 2 experts.
    let expensive_layer_weights = TestExpertPage::filled(&runtime, 2, 2048);
    let cheaper_layer_weights = TestExpertPage::filled(&runtime, 2, 512);
    astro_expert_cache
        .insert_streamed_experts(&runtime, 0, &[1, 2], &expensive_layer_weights, &[], 8)
        .expect("expensive layer seats");
    astro_expert_cache
        .insert_streamed_experts(&runtime, 1, &[1, 2], &cheaper_layer_weights, &[], 8)
        .expect("cheaper layer seats");
    let expensive_table_bytes = expensive_layer_weights.resident_payload_byte_count();

    // Trim to exactly the expensive table's bytes: tie-break must evict the cheaper layer 1
    // rather than dropping expensive layer 0 first.
    let reclamation = astro_expert_cache.set_capacity(expensive_table_bytes);

    assert_eq!(reclamation.released_partial_layer_count, 1);
    assert_eq!(astro_expert_cache.occupied_slot_count(0), 2);
    assert_eq!(astro_expert_cache.occupied_slot_count(1), 0);
}

#[test]
#[serial_test::file_serial]
fn should_report_whether_layer_completion_fits_remaining_astro_expert_cache_capacity() {
    let runtime = test_runtime();
    let mut astro_expert_cache = TestAstroExpertCache::new(2);
    let expert_capacity = 8_usize;
    let initial_weights = streamed_weights_for_expert_count(&runtime, 2);
    let exact_complete_bytes =
        u64::try_from(expert_capacity).unwrap() * STREAMED_PER_EXPERT_PAYLOAD_BYTES;

    // Negative: absent layer cannot complete.
    astro_expert_cache.set_capacity(exact_complete_bytes);
    assert!(!astro_expert_cache.can_fit_layer_completion(0, expert_capacity));

    // Seed layer 0 with 2 experts: completing to 8 experts needs 6 more slots.
    astro_expert_cache
        .insert_streamed_experts(&runtime, 0, &[0, 1], &initial_weights, &[], 8)
        .expect("layer 0 seeds");
    // Boundary: exact capacity fits.
    assert!(astro_expert_cache.can_fit_layer_completion(0, expert_capacity));
    // Negative: one byte below exact capacity does not fit.
    astro_expert_cache.set_capacity(exact_complete_bytes - 1);
    assert!(!astro_expert_cache.can_fit_layer_completion(0, expert_capacity));
}
