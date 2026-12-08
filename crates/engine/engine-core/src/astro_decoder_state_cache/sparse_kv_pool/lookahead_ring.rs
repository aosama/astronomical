//! Bounded lookahead prefetch ring (`Design 3`, issue #3076) coupling
//! `SparseKvPoolIndex` slot planning with `PagedKvStore`'s split
//! `issue_reads` / `finish_reads` asynchronous storage pipeline.
//!
//! For models trained with `L` layers of pre-MoE lookahead (`lookahead_layers = L`):
//! - Layers `0..L` stay pinned in unified memory and never enter this ring.
//! - Right after layer `l - L` finishes its attention sub-block, the engine
//!   calls [`LookaheadSparseReadRing::issue_lookahead_layer`] for target layer
//!   `l`, which reserves slots in the global pool, pins those slots against
//!   eviction by intervening layers, and dispatches `PagedKvStore::issue_reads`
//!   without blocking.
//! - Right before layer `l` launches sparse attention, the engine calls
//!   [`LookaheadSparseReadRing::finish_target_layer`] to collect completed
//!   payloads, release in-flight pins, and hand ready slots to GPU hydration.

use std::collections::{HashSet, VecDeque};

use thiserror::Error;

use crate::astro_ssd_prompt_cache::paged_kv_store::{
    CompletedPagedKvRead, PagedKvStore, PagedKvStoreError, PendingPagedKvRead,
};
use crate::async_storage_io::AsyncBlockReader;
use crate::sparse_attention_spec::lookahead_ring_capacity_for_depth;

use super::index::SparseKvPoolIndex;
use super::types::{PlannedLayerSlots, SparseKvPoolError};

/// Borrowed block-selection request for scheduling one offloaded target layer
/// `lookahead_layers` ahead of its attention step.
#[derive(Clone, Copy, Debug)]
pub struct LookaheadLayerRequest<'a> {
    pub target_layer_index: u16,
    pub request_generation: u64,
    pub selected_blocks_by_query_row: &'a [&'a [u32]],
    pub pinned_blocks: &'a [u32],
}

/// One in-flight lookahead read set scheduled `lookahead_layers` ahead of its
/// consuming sparse attention layer.
pub struct PreparedSparseLayerReadSet {
    target_layer_index: u16,
    planned_slots: PlannedLayerSlots,
    pinned_physical_slots: Vec<u32>,
    pending_read: Option<PendingPagedKvRead>,
}

impl PreparedSparseLayerReadSet {
    #[must_use]
    pub const fn target_layer_index(&self) -> u16 {
        self.target_layer_index
    }

    #[must_use]
    pub fn planned_slots(&self) -> &PlannedLayerSlots {
        &self.planned_slots
    }

    #[must_use]
    pub fn has_pending_storage_read(&self) -> bool {
        self.pending_read.is_some()
    }
}

/// Completed lookahead layer read set popped right before `target_layer_index`
/// executes sparse attention.
#[derive(Debug)]
pub struct LookaheadStepCompletion {
    pub target_layer_index: u16,
    pub planned_slots: PlannedLayerSlots,
    pub completed_read: Option<CompletedPagedKvRead>,
}

/// Typed errors returned by [`LookaheadSparseReadRing`].
#[derive(Debug, Error)]
pub enum LookaheadReadRingError {
    #[error("lookahead read ring is disabled when lookahead_layers == 0")]
    LookaheadDisabled,
    #[error(
        "target layer {target_layer_index} is pinned in unified memory (pinned_layer_count = {pinned_layer_count})"
    )]
    PinnedLayerCannotBeOffloaded {
        target_layer_index: u16,
        pinned_layer_count: u8,
    },
    #[error("lookahead read ring is full ({in_flight_count} / {ring_capacity} entries in flight)")]
    RingCapacityExceeded {
        in_flight_count: usize,
        ring_capacity: usize,
    },
    #[error("target layer {target_layer_index} is already queued in the lookahead read ring")]
    DuplicateTargetLayer { target_layer_index: u16 },
    #[error("no prepared lookahead read set queued for expected layer {expected_layer_index}")]
    MissingPreparedLayer { expected_layer_index: u16 },
    #[error(
        "lookahead FIFO order mismatch: expected layer {expected_layer_index}, found {actual_layer_index}"
    )]
    UnexpectedTargetLayer {
        expected_layer_index: u16,
        actual_layer_index: u16,
    },
    #[error(transparent)]
    Pool(#[from] SparseKvPoolError),
    #[error(transparent)]
    Store(#[from] PagedKvStoreError),
}

/// Per-request bounded FIFO ring holding up to `lookahead_layers + 1`
/// overlapping [`PreparedSparseLayerReadSet`] entries.
pub struct LookaheadSparseReadRing {
    lookahead_layers: u8,
    ring_capacity: usize,
    entries: VecDeque<PreparedSparseLayerReadSet>,
}

impl LookaheadSparseReadRing {
    /// Creates a ring for a model with `lookahead_layers` lookahead depth.
    /// When `lookahead_layers == 0`, the ring has zero capacity and bypasses
    /// lookahead scheduling cleanly.
    #[must_use]
    pub fn new(lookahead_layers: u8) -> Self {
        let ring_capacity = lookahead_ring_capacity_for_depth(lookahead_layers);
        Self {
            lookahead_layers,
            ring_capacity,
            entries: VecDeque::with_capacity(ring_capacity),
        }
    }

    #[must_use]
    pub const fn lookahead_layers(&self) -> u8 {
        self.lookahead_layers
    }

    #[must_use]
    pub const fn ring_capacity(&self) -> usize {
        self.ring_capacity
    }

    #[must_use]
    pub fn in_flight_count(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Leading layers `0..lookahead_layers` always run layer-local indexing
    /// and remain pinned in unified memory.
    #[must_use]
    pub const fn is_layer_pinned(&self, sparse_layer_index: u16) -> bool {
        sparse_layer_index < self.lookahead_layers as u16
    }

    /// Target offloaded layer predicted at `producer_layer_index`, or `None`
    /// when lookahead is disabled or past `total_sparse_layers`.
    #[must_use]
    pub const fn target_layer_for_producer(
        &self,
        producer_layer: u16,
        layer_count: u16,
    ) -> Option<u16> {
        let depth = self.lookahead_layers as u16;
        if depth == 0 {
            return None;
        }
        match producer_layer.checked_add(depth) {
            Some(target) if target < layer_count => Some(target),
            _ => None,
        }
    }

    /// Plans `request.target_layer_index` against the global pool, pins its
    /// reserved physical slots against eviction by intervening layers,
    /// dispatches any cold misses asynchronously through
    /// `PagedKvStore::issue_reads`, and enqueues the entry in FIFO order.
    ///
    /// Returns the number of cold misses dispatched asynchronously (`0` when
    /// every selected block was already resident in unified memory).
    pub fn issue_lookahead_layer(
        &mut self,
        request: &LookaheadLayerRequest<'_>,
        pool_index: &mut SparseKvPoolIndex,
        paged_store: &PagedKvStore,
        reader: &dyn AsyncBlockReader,
    ) -> Result<usize, LookaheadReadRingError> {
        self.validate_issue_preconditions(request.target_layer_index)?;
        let planned_slots = pool_index.access_layer_step(
            request.request_generation,
            request.target_layer_index,
            request.selected_blocks_by_query_row,
            request.pinned_blocks,
        )?;
        let pinned_physical_slots = unique_physical_slots(&planned_slots.physical_slot_table);
        pool_index.pin_physical_slots(&pinned_physical_slots)?;

        let miss_count = planned_slots.misses.len();
        let pending_read = if planned_slots.misses.is_empty() {
            None
        } else {
            match paged_store.issue_reads(reader, &planned_slots.misses) {
                Ok(pending) => Some(pending),
                Err(store_error) => {
                    // Roll back in-flight pins so a storage dispatch failure
                    // never leaks pinned pool slots.
                    pool_index.unpin_physical_slots(&pinned_physical_slots);
                    return Err(LookaheadReadRingError::Store(store_error));
                }
            }
        };

        self.entries.push_back(PreparedSparseLayerReadSet {
            target_layer_index: request.target_layer_index,
            planned_slots,
            pinned_physical_slots,
            pending_read,
        });
        Ok(miss_count)
    }

    /// Pops the oldest prepared entry, verifies FIFO match with
    /// `expected_layer_index`, collects any in-flight NVMe read via
    /// `PagedKvStore::finish_reads`, and releases the entry's in-flight pool
    /// slot pins so subsequent layers may reclaim them after attention finishes.
    pub fn finish_target_layer(
        &mut self,
        expected_layer_index: u16,
        pool_index: &mut SparseKvPoolIndex,
        paged_store: &PagedKvStore,
        reader: &dyn AsyncBlockReader,
    ) -> Result<LookaheadStepCompletion, LookaheadReadRingError> {
        let Some(front_entry) = self.entries.front() else {
            return Err(LookaheadReadRingError::MissingPreparedLayer {
                expected_layer_index,
            });
        };
        if front_entry.target_layer_index != expected_layer_index {
            return Err(LookaheadReadRingError::UnexpectedTargetLayer {
                expected_layer_index,
                actual_layer_index: front_entry.target_layer_index,
            });
        }
        let prepared = self
            .entries
            .pop_front()
            .expect("front entry existence just checked");
        pool_index.unpin_physical_slots(&prepared.pinned_physical_slots);
        let completed_read = match prepared.pending_read {
            Some(pending) => Some(paged_store.finish_reads(reader, pending)?),
            None => None,
        };
        Ok(LookaheadStepCompletion {
            target_layer_index: prepared.target_layer_index,
            planned_slots: prepared.planned_slots,
            completed_read,
        })
    }

    /// Cancels all in-flight lookahead entries and releases their in-flight
    /// pool slot pins (safe to call on request cancellation or error recovery).
    pub fn clear(&mut self, pool_index: &mut SparseKvPoolIndex) {
        while let Some(prepared) = self.entries.pop_front() {
            pool_index.unpin_physical_slots(&prepared.pinned_physical_slots);
            drop(prepared.pending_read);
        }
    }

    fn validate_issue_preconditions(
        &self,
        target_layer_index: u16,
    ) -> Result<(), LookaheadReadRingError> {
        if self.lookahead_layers == 0 {
            return Err(LookaheadReadRingError::LookaheadDisabled);
        }
        if self.is_layer_pinned(target_layer_index) {
            return Err(LookaheadReadRingError::PinnedLayerCannotBeOffloaded {
                target_layer_index,
                pinned_layer_count: self.lookahead_layers,
            });
        }
        if self.entries.len() >= self.ring_capacity {
            return Err(LookaheadReadRingError::RingCapacityExceeded {
                in_flight_count: self.entries.len(),
                ring_capacity: self.ring_capacity,
            });
        }
        for existing in &self.entries {
            if existing.target_layer_index == target_layer_index {
                return Err(LookaheadReadRingError::DuplicateTargetLayer { target_layer_index });
            }
        }
        Ok(())
    }
}

fn unique_physical_slots(physical_slot_table: &[u32]) -> Vec<u32> {
    let mut seen = HashSet::with_capacity(physical_slot_table.len());
    let mut unique = Vec::with_capacity(physical_slot_table.len());
    for &slot_id in physical_slot_table {
        if seen.insert(slot_id) {
            unique.push(slot_id);
        }
    }
    unique
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tempfile::tempdir;

    use crate::astro_ssd_prompt_cache::paged_kv_store::{
        PagedKvBlockId, PagedKvStore, PagedKvStoreHeader,
    };
    use crate::async_storage_io::PosixPreadPool;

    use super::*;

    fn create_test_store(
        layer_count: u16,
        blocks_per_layer: u32,
        payload_bytes: u32,
    ) -> (tempfile::TempDir, PagedKvStore) {
        let dir = tempdir().expect("create temp dir");
        let file_path = dir.path().join("lookahead_ring_test.kv");
        let header = PagedKvStoreHeader::new(
            payload_bytes,
            payload_bytes,
            u32::from(layer_count),
            1,
            16,
            256,
            1,
        )
        .expect("valid header");
        let mut store = PagedKvStore::create(&file_path, header).expect("create paged store");
        for layer_index in 0..layer_count {
            for block_id in 0..blocks_per_layer {
                let fill_byte = expected_fill_byte(layer_index, block_id);
                let payload = vec![fill_byte; payload_bytes as usize];
                store
                    .write_block_sync(
                        PagedKvBlockId {
                            layer_index,
                            block_id,
                        },
                        &payload,
                    )
                    .expect("write test block");
            }
        }
        (dir, store)
    }

    fn expected_fill_byte(layer_index: u16, block_id: u32) -> u8 {
        ((layer_index as u8).wrapping_mul(31))
            .wrapping_add(block_id as u8)
            .wrapping_add(1)
    }

    fn issue_single_row(
        ring: &mut LookaheadSparseReadRing,
        target_layer_index: u16,
        request_generation: u64,
        selected_blocks: &[u32],
        pool: &mut SparseKvPoolIndex,
        store: &PagedKvStore,
        reader: &PosixPreadPool,
    ) -> Result<usize, LookaheadReadRingError> {
        let rows = [selected_blocks];
        let request = LookaheadLayerRequest {
            target_layer_index,
            request_generation,
            selected_blocks_by_query_row: &rows,
            pinned_blocks: &[],
        };
        ring.issue_lookahead_layer(&request, pool, store, reader)
    }

    fn assert_completed_layer_bytes(
        completed: LookaheadStepCompletion,
        expected_layer: u16,
        expected_block_count: usize,
        payload_bytes: usize,
    ) {
        assert_eq!(completed.target_layer_index, expected_layer);
        let read = completed
            .completed_read
            .expect("first pass cold blocks should have storage read");
        let slices = read.payload_slices();
        assert_eq!(slices.len(), expected_block_count);
        for (fetch, payload) in read.fetches().iter().zip(slices.iter()) {
            let expected =
                expected_fill_byte(fetch.block_key.layer_index, fetch.block_key.block_id);
            assert_eq!(payload.len(), payload_bytes);
            assert!(payload.iter().all(|&byte| byte == expected));
        }
    }

    #[test]
    fn should_reject_issue_when_disabled_pinned_duplicate_or_full() {
        let (_dir, store) = create_test_store(8, 4, 4_096);
        let reader = PosixPreadPool::new(4);
        let mut pool = SparseKvPoolIndex::new(32).expect("pool");
        let generation = pool.allocate_request_generation();

        let mut disabled_ring = LookaheadSparseReadRing::new(0);
        assert_eq!(disabled_ring.ring_capacity(), 0);
        assert_eq!(disabled_ring.target_layer_for_producer(0, 8), None);
        assert!(matches!(
            issue_single_row(
                &mut disabled_ring,
                2,
                generation,
                &[0, 1],
                &mut pool,
                &store,
                &reader
            ),
            Err(LookaheadReadRingError::LookaheadDisabled)
        ));

        let mut ring = LookaheadSparseReadRing::new(2);
        assert_eq!(ring.ring_capacity(), 3);
        assert!(matches!(
            issue_single_row(
                &mut ring,
                1,
                generation,
                &[0, 1],
                &mut pool,
                &store,
                &reader
            ),
            Err(LookaheadReadRingError::PinnedLayerCannotBeOffloaded {
                target_layer_index: 1,
                pinned_layer_count: 2,
            })
        ));

        issue_single_row(&mut ring, 2, generation, &[0], &mut pool, &store, &reader)
            .expect("issue layer 2");
        assert!(matches!(
            issue_single_row(&mut ring, 2, generation, &[0], &mut pool, &store, &reader),
            Err(LookaheadReadRingError::DuplicateTargetLayer {
                target_layer_index: 2,
            })
        ));

        issue_single_row(&mut ring, 3, generation, &[0], &mut pool, &store, &reader)
            .expect("issue layer 3");
        issue_single_row(&mut ring, 4, generation, &[0], &mut pool, &store, &reader)
            .expect("issue layer 4");
        assert!(matches!(
            issue_single_row(&mut ring, 5, generation, &[0], &mut pool, &store, &reader),
            Err(LookaheadReadRingError::RingCapacityExceeded {
                in_flight_count: 3,
                ring_capacity: 3,
            })
        ));

        assert!(matches!(
            ring.finish_target_layer(3, &mut pool, &store, &reader),
            Err(LookaheadReadRingError::UnexpectedTargetLayer {
                expected_layer_index: 3,
                actual_layer_index: 2,
            })
        ));

        ring.clear(&mut pool);
        assert!(ring.is_empty());
        assert_eq!(pool.inflight_pinned_slot_count(), 0);
        assert!(matches!(
            ring.finish_target_layer(2, &mut pool, &store, &reader),
            Err(LookaheadReadRingError::MissingPreparedLayer {
                expected_layer_index: 2,
            })
        ));
    }

    #[test]
    fn should_protect_inflight_lookahead_slots_from_eviction_and_rollback_on_missing_block() {
        let (_dir, store) = create_test_store(6, 4, 4_096);
        let reader = PosixPreadPool::new(4);
        let mut pool = SparseKvPoolIndex::new(4).expect("tight pool");
        let generation = pool.allocate_request_generation();
        let mut ring = LookaheadSparseReadRing::new(2);

        issue_single_row(
            &mut ring,
            2,
            generation,
            &[0, 1],
            &mut pool,
            &store,
            &reader,
        )
        .expect("issue layer 2");
        issue_single_row(
            &mut ring,
            3,
            generation,
            &[0, 1],
            &mut pool,
            &store,
            &reader,
        )
        .expect("issue layer 3");
        assert_eq!(pool.inflight_pinned_slot_count(), 4);

        let capacity_error = issue_single_row(
            &mut ring,
            4,
            generation,
            &[0, 1],
            &mut pool,
            &store,
            &reader,
        );
        assert!(matches!(
            capacity_error,
            Err(LookaheadReadRingError::Pool(
                SparseKvPoolError::WorkingSetExceedsPoolCapacity { .. }
            ))
        ));

        let layer2 = ring
            .finish_target_layer(2, &mut pool, &store, &reader)
            .expect("finish layer 2");
        assert_eq!(layer2.target_layer_index, 2);
        assert_eq!(pool.inflight_pinned_slot_count(), 2);

        let missing_error =
            issue_single_row(&mut ring, 4, generation, &[99], &mut pool, &store, &reader);
        assert!(matches!(
            missing_error,
            Err(LookaheadReadRingError::Store(_))
        ));
        assert_eq!(pool.inflight_pinned_slot_count(), 2);

        ring.clear(&mut pool);
        assert_eq!(pool.inflight_pinned_slot_count(), 0);
    }

    #[test]
    fn should_overlap_lookahead_2_pipeline_across_six_layers_with_exact_bytes() {
        let payload_bytes = 4_096_u32;
        let (_dir, store) = create_test_store(6, 8, payload_bytes);
        let reader = PosixPreadPool::new(8);
        let mut pool = SparseKvPoolIndex::new(64).expect("pool");
        let generation = pool.allocate_request_generation();
        let mut ring = LookaheadSparseReadRing::new(2);

        let selected_per_layer: [Vec<u32>; 6] = [
            vec![0, 1],
            vec![0, 1],
            vec![0, 2, 4, 6],
            vec![1, 3, 5, 7],
            vec![0, 1, 6, 7],
            vec![2, 3, 4, 5],
        ];

        for current_layer in 0_u16..6 {
            if !ring.is_layer_pinned(current_layer) {
                let completed = ring
                    .finish_target_layer(current_layer, &mut pool, &store, &reader)
                    .expect("finish target layer");
                assert_completed_layer_bytes(
                    completed,
                    current_layer,
                    selected_per_layer[current_layer as usize].len(),
                    payload_bytes as usize,
                );
            }
            if let Some(target_layer) = ring.target_layer_for_producer(current_layer, 6) {
                let target_blocks = selected_per_layer[target_layer as usize].as_slice();
                let dispatched = issue_single_row(
                    &mut ring,
                    target_layer,
                    generation,
                    target_blocks,
                    &mut pool,
                    &store,
                    &reader,
                )
                .expect("issue lookahead layer");
                assert_eq!(dispatched, target_blocks.len());
            }
            std::thread::sleep(Duration::from_micros(500));
        }

        assert!(ring.is_empty());
        assert_eq!(pool.inflight_pinned_slot_count(), 0);

        let second_pass_misses = issue_single_row(
            &mut ring,
            2,
            generation,
            selected_per_layer[2].as_slice(),
            &mut pool,
            &store,
            &reader,
        )
        .expect("second pass issue");
        assert_eq!(second_pass_misses, 0);
        let second_pass_completed = ring
            .finish_target_layer(2, &mut pool, &store, &reader)
            .expect("second pass finish");
        assert!(second_pass_completed.completed_read.is_none());
        assert_eq!(second_pass_completed.planned_slots.unique_hit_count, 4);
    }
}
