//! Dense-array doubly-linked exact-LRU index for the global cross-layer sparse
//! `astro_decoder_state_cache` pool.
//!
//! All slots live in a single contiguous `Vec<PoolSlotEntry>` linked by `u32`
//! indices (`NONE_SLOT` sentinel), avoiding heap pointer chasing on every
//! touch/evict. Request lifecycles use monotonic generation tokens so dropping
//! a finished or cancelled request invalidates all of its slots in O(1).

use std::collections::{HashMap, HashSet};

use super::types::{
    ColdBlockFetch, DeduplicatedBlockSelection, PlannedLayerSlots, SparseKvBlockKey,
    SparseKvPoolError, SparseKvPoolStats,
};

const NONE_SLOT: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct PoolSlotEntry {
    resident_key: Option<SparseKvBlockKey>,
    prev_slot: u32,
    next_slot: u32,
    /// Equal to `SparseKvPoolIndex::step_epoch` while pinned by the step
    /// currently being planned so eviction can never reclaim an active slot.
    pinned_epoch: u64,
    /// Reference count of in-flight lookahead ring entries reserving this slot
    /// across overlapping layers (`Design 3`, issue #3076).
    inflight_pin_count: u32,
}

impl Default for PoolSlotEntry {
    fn default() -> Self {
        Self {
            resident_key: None,
            prev_slot: NONE_SLOT,
            next_slot: NONE_SLOT,
            pinned_epoch: 0,
            inflight_pin_count: 0,
        }
    }
}

/// Deduplicates logical `block_id`s across all query rows in a decode or
/// speculative verification step, preserving deterministic first-seen order.
#[must_use]
pub fn deduplicate_selected_blocks(
    selected_blocks_by_query_row: &[&[u32]],
) -> DeduplicatedBlockSelection {
    let mut raw_selection_count = 0_usize;
    for row_blocks in selected_blocks_by_query_row {
        raw_selection_count += row_blocks.len();
    }
    let mut seen_blocks = HashSet::with_capacity(raw_selection_count.min(4_096));
    let mut unique_block_ids = Vec::with_capacity(raw_selection_count.min(4_096));
    for row_blocks in selected_blocks_by_query_row {
        for &block_id in *row_blocks {
            if seen_blocks.insert(block_id) {
                unique_block_ids.push(block_id);
            }
        }
    }
    let deduplicated_selection_count = raw_selection_count.saturating_sub(unique_block_ids.len());
    DeduplicatedBlockSelection {
        unique_block_ids,
        raw_selection_count,
        deduplicated_selection_count,
    }
}

/// Global cross-layer exact-LRU slot allocator shared across all sparse
/// full-attention layers and active requests.
#[derive(Debug)]
pub struct SparseKvPoolIndex {
    slots: Vec<PoolSlotEntry>,
    free_slots: Vec<u32>,
    key_to_slot: HashMap<SparseKvBlockKey, u32>,
    mru_head: u32,
    lru_tail: u32,
    step_epoch: u64,
    next_request_generation: u64,
    active_generations: HashSet<u64>,
    resident_count_by_generation: HashMap<u64, usize>,
    stale_resident_slot_count: usize,
    inflight_pinned_slot_count: usize,
    stats: SparseKvPoolStats,
}

impl SparseKvPoolIndex {
    /// Creates an empty global pool with `pool_slot_count` physical slots.
    pub fn new(pool_slot_count: usize) -> Result<Self, SparseKvPoolError> {
        if pool_slot_count == 0
            || pool_slot_count >= usize::try_from(NONE_SLOT).unwrap_or(usize::MAX)
        {
            return Err(SparseKvPoolError::ZeroPoolCapacity);
        }
        let free_slots: Vec<u32> = (0..pool_slot_count as u32).rev().collect();
        Ok(Self {
            slots: vec![PoolSlotEntry::default(); pool_slot_count],
            free_slots,
            key_to_slot: HashMap::with_capacity(pool_slot_count),
            mru_head: NONE_SLOT,
            lru_tail: NONE_SLOT,
            step_epoch: 0,
            next_request_generation: 1,
            active_generations: HashSet::new(),
            resident_count_by_generation: HashMap::new(),
            stale_resident_slot_count: 0,
            inflight_pinned_slot_count: 0,
            stats: SparseKvPoolStats::default(),
        })
    }

    #[must_use]
    pub fn capacity_slots(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub fn inflight_pinned_slot_count(&self) -> usize {
        self.inflight_pinned_slot_count
    }

    /// Pins physical slots reserved by an in-flight lookahead entry so no
    /// intervening layer can evict them before `finish_target_layer` completes.
    pub fn pin_physical_slots(
        &mut self,
        physical_slot_ids: &[u32],
    ) -> Result<(), SparseKvPoolError> {
        for &physical_slot_id in physical_slot_ids {
            if (physical_slot_id as usize) >= self.slots.len() {
                return Err(SparseKvPoolError::SlotOutOfBounds {
                    physical_slot_id,
                    pool_capacity_slots: self.slots.len(),
                });
            }
        }
        for &physical_slot_id in physical_slot_ids {
            let entry = &mut self.slots[physical_slot_id as usize];
            if entry.inflight_pin_count == 0 {
                self.inflight_pinned_slot_count += 1;
            }
            entry.inflight_pin_count = entry.inflight_pin_count.saturating_add(1);
        }
        Ok(())
    }

    /// Releases physical slot pins held by a consumed or cancelled lookahead entry.
    pub fn unpin_physical_slots(&mut self, physical_slot_ids: &[u32]) {
        for &physical_slot_id in physical_slot_ids {
            if let Some(entry) = self.slots.get_mut(physical_slot_id as usize)
                && entry.inflight_pin_count > 0
            {
                entry.inflight_pin_count -= 1;
                if entry.inflight_pin_count == 0 {
                    self.inflight_pinned_slot_count =
                        self.inflight_pinned_slot_count.saturating_sub(1);
                }
            }
        }
    }

    #[must_use]
    pub fn stats(&self) -> SparseKvPoolStats {
        self.stats
    }

    /// Registers a new request generation so its blocks can reside in the pool.
    pub fn allocate_request_generation(&mut self) -> u64 {
        let generation = self.next_request_generation;
        self.next_request_generation = self.next_request_generation.saturating_add(1);
        self.active_generations.insert(generation);
        generation
    }

    /// Invalidates all blocks belonging to `request_generation` in O(1).
    ///
    /// Slots owned by the invalidated generation are never served as hits and
    /// are reclaimed lazily ahead of live-request slots on subsequent misses.
    pub fn invalidate_request_generation(&mut self, request_generation: u64) -> bool {
        let was_active = self.active_generations.remove(&request_generation);
        if was_active {
            let stale_count = self
                .resident_count_by_generation
                .remove(&request_generation)
                .unwrap_or(0);
            self.stale_resident_slot_count =
                self.stale_resident_slot_count.saturating_add(stale_count);
        }
        was_active
    }

    /// Returns the resident physical slot ID if `block_key` is currently held
    /// and its generation is still active (without modifying LRU order).
    #[must_use]
    pub fn lookup_resident_slot(&self, block_key: SparseKvBlockKey) -> Option<u32> {
        if !self
            .active_generations
            .contains(&block_key.request_generation)
        {
            return None;
        }
        self.key_to_slot.get(&block_key).copied()
    }

    /// Admits or touches one newly completed (or warm-up) block into MRU,
    /// returning `(physical_slot_id, was_already_resident)`.
    pub fn admit_or_touch_block(
        &mut self,
        block_key: SparseKvBlockKey,
    ) -> Result<(u32, bool), SparseKvPoolError> {
        self.ensure_active_generation(block_key.request_generation)?;
        self.step_epoch = self.step_epoch.saturating_add(1);
        if let Some(&slot_id) = self.key_to_slot.get(&block_key) {
            self.slots[slot_id as usize].pinned_epoch = self.step_epoch;
            self.move_slot_to_mru(slot_id);
            return Ok((slot_id, true));
        }
        let claimed_slot = self.claim_slot_for_key(block_key)?;
        Ok((claimed_slot, false))
    }

    /// Plans one sparse full-attention layer step: deduplicates blocks across
    /// query rows, pins the full step working set (`selected ∪ pinned`), touches
    /// hits to MRU, claims LRU slots for misses, and returns physical slot IDs.
    pub fn access_layer_step(
        &mut self,
        request_generation: u64,
        layer_index: u16,
        selected_blocks_by_query_row: &[&[u32]],
        pinned_blocks: &[u32],
    ) -> Result<PlannedLayerSlots, SparseKvPoolError> {
        self.ensure_active_generation(request_generation)?;
        let kept_blocks_per_row = validate_rectangular_rows(selected_blocks_by_query_row)?;
        let deduplicated = deduplicate_selected_blocks(selected_blocks_by_query_row);
        let working_set = collect_step_working_set(&deduplicated.unique_block_ids, pinned_blocks);
        self.ensure_capacity_for_step(
            request_generation,
            layer_index,
            &deduplicated.unique_block_ids,
            &working_set,
        )?;
        self.step_epoch = self.step_epoch.saturating_add(1);
        let current_epoch = self.step_epoch;
        self.pin_resident_working_set(request_generation, layer_index, &working_set, current_epoch);

        let mut misses = Vec::new();
        let mut unique_hit_count = 0_usize;
        let mut block_to_slot = HashMap::with_capacity(working_set.len());
        for &block_id in &deduplicated.unique_block_ids {
            let block_key = SparseKvBlockKey {
                request_generation,
                layer_index,
                block_id,
            };
            let slot_id = self.access_one_block(block_key, &mut misses, &mut unique_hit_count)?;
            block_to_slot.insert(block_id, slot_id);
        }
        for &pinned_block_id in pinned_blocks {
            if block_to_slot.contains_key(&pinned_block_id) {
                continue;
            }
            let block_key = SparseKvBlockKey {
                request_generation,
                layer_index,
                block_id: pinned_block_id,
            };
            if let Some(&slot_id) = self.key_to_slot.get(&block_key) {
                self.move_slot_to_mru(slot_id);
            }
        }
        self.stats.raw_selection_count += deduplicated.raw_selection_count as u64;
        self.stats.unique_access_count += deduplicated.unique_block_ids.len() as u64;
        self.stats.deduplicated_selection_count += deduplicated.deduplicated_selection_count as u64;
        self.stats.hit_count += unique_hit_count as u64;
        self.stats.miss_count += misses.len() as u64;

        let physical_slot_table = build_physical_slot_table(
            selected_blocks_by_query_row,
            kept_blocks_per_row,
            &block_to_slot,
        );
        Ok(PlannedLayerSlots {
            physical_slot_table,
            query_row_count: selected_blocks_by_query_row.len(),
            kept_blocks_per_row,
            misses,
            unique_hit_count,
            deduplicated_selection_count: deduplicated.deduplicated_selection_count,
        })
    }

    fn ensure_active_generation(&self, request_generation: u64) -> Result<(), SparseKvPoolError> {
        if !self.active_generations.contains(&request_generation) {
            return Err(SparseKvPoolError::InactiveRequestGeneration { request_generation });
        }
        Ok(())
    }

    fn ensure_capacity_for_step(
        &self,
        request_generation: u64,
        layer_index: u16,
        unique_selected_blocks: &[u32],
        working_set: &[u32],
    ) -> Result<(), SparseKvPoolError> {
        let mut resident_unpinned_in_working_set = 0_usize;
        for &block_id in working_set {
            let block_key = SparseKvBlockKey {
                request_generation,
                layer_index,
                block_id,
            };
            if let Some(&slot_id) = self.key_to_slot.get(&block_key)
                && self.slots[slot_id as usize].inflight_pin_count == 0
            {
                resident_unpinned_in_working_set += 1;
            }
        }
        let mut miss_count = 0_usize;
        for &block_id in unique_selected_blocks {
            let block_key = SparseKvBlockKey {
                request_generation,
                layer_index,
                block_id,
            };
            if !self.key_to_slot.contains_key(&block_key) {
                miss_count += 1;
            }
        }
        let required_slots = working_set.len().max(
            self.inflight_pinned_slot_count
                .saturating_add(resident_unpinned_in_working_set)
                .saturating_add(miss_count),
        );
        if required_slots > self.slots.len() {
            return Err(SparseKvPoolError::WorkingSetExceedsPoolCapacity {
                required_slots,
                pool_capacity_slots: self.slots.len(),
            });
        }
        Ok(())
    }

    fn pin_resident_working_set(
        &mut self,
        request_generation: u64,
        layer_index: u16,
        working_set: &[u32],
        current_epoch: u64,
    ) {
        for &block_id in working_set {
            let block_key = SparseKvBlockKey {
                request_generation,
                layer_index,
                block_id,
            };
            if let Some(&slot_id) = self.key_to_slot.get(&block_key) {
                self.slots[slot_id as usize].pinned_epoch = current_epoch;
            }
        }
    }

    fn access_one_block(
        &mut self,
        block_key: SparseKvBlockKey,
        misses: &mut Vec<ColdBlockFetch>,
        unique_hit_count: &mut usize,
    ) -> Result<u32, SparseKvPoolError> {
        if let Some(&slot_id) = self.key_to_slot.get(&block_key) {
            self.slots[slot_id as usize].pinned_epoch = self.step_epoch;
            self.move_slot_to_mru(slot_id);
            *unique_hit_count += 1;
            return Ok(slot_id);
        }
        let claimed_slot = self.claim_slot_for_key(block_key)?;
        misses.push(ColdBlockFetch {
            block_key,
            physical_slot_id: claimed_slot,
        });
        Ok(claimed_slot)
    }

    fn claim_slot_for_key(
        &mut self,
        block_key: SparseKvBlockKey,
    ) -> Result<u32, SparseKvPoolError> {
        let slot_id = if let Some(free_slot_id) = self.free_slots.pop() {
            free_slot_id
        } else {
            self.evict_lru_unpinned_slot()?
        };
        let entry = &mut self.slots[slot_id as usize];
        entry.resident_key = Some(block_key);
        entry.pinned_epoch = self.step_epoch;
        self.key_to_slot.insert(block_key, slot_id);
        *self
            .resident_count_by_generation
            .entry(block_key.request_generation)
            .or_insert(0) += 1;
        self.push_slot_to_mru(slot_id);
        Ok(slot_id)
    }

    fn evict_lru_unpinned_slot(&mut self) -> Result<u32, SparseKvPoolError> {
        let mut cursor = self.lru_tail;
        let mut first_live_unpinned = NONE_SLOT;
        let prefer_stale_scan = self.stale_resident_slot_count > 0;
        while cursor != NONE_SLOT {
            let entry = self.slots[cursor as usize];
            if entry.pinned_epoch != self.step_epoch && entry.inflight_pin_count == 0 {
                if !prefer_stale_scan {
                    return Ok(self.reclaim_slot(cursor, false));
                }
                let is_stale_generation = entry.resident_key.is_some_and(|resident_key| {
                    !self
                        .active_generations
                        .contains(&resident_key.request_generation)
                });
                if is_stale_generation {
                    return Ok(self.reclaim_slot(cursor, true));
                }
                if first_live_unpinned == NONE_SLOT {
                    first_live_unpinned = cursor;
                }
            }
            cursor = entry.prev_slot;
        }
        if first_live_unpinned != NONE_SLOT {
            return Ok(self.reclaim_slot(first_live_unpinned, false));
        }
        Err(SparseKvPoolError::WorkingSetExceedsPoolCapacity {
            required_slots: self.slots.len() + 1,
            pool_capacity_slots: self.slots.len(),
        })
    }

    fn reclaim_slot(&mut self, slot_id: u32, is_stale_generation: bool) -> u32 {
        self.unlink_slot(slot_id);
        if let Some(evicted_key) = self.slots[slot_id as usize].resident_key.take() {
            self.key_to_slot.remove(&evicted_key);
            if is_stale_generation {
                self.stale_resident_slot_count = self.stale_resident_slot_count.saturating_sub(1);
                self.stats.invalidated_reclaim_count += 1;
            } else {
                if let Some(count) = self
                    .resident_count_by_generation
                    .get_mut(&evicted_key.request_generation)
                {
                    *count = count.saturating_sub(1);
                }
                self.stats.eviction_count += 1;
            }
        }
        slot_id
    }

    fn move_slot_to_mru(&mut self, slot_id: u32) {
        if self.mru_head == slot_id {
            return;
        }
        self.unlink_slot(slot_id);
        self.push_slot_to_mru(slot_id);
    }

    fn unlink_slot(&mut self, slot_id: u32) {
        let entry = self.slots[slot_id as usize];
        if entry.prev_slot != NONE_SLOT {
            self.slots[entry.prev_slot as usize].next_slot = entry.next_slot;
        } else if self.mru_head == slot_id {
            self.mru_head = entry.next_slot;
        }
        if entry.next_slot != NONE_SLOT {
            self.slots[entry.next_slot as usize].prev_slot = entry.prev_slot;
        } else if self.lru_tail == slot_id {
            self.lru_tail = entry.prev_slot;
        }
        let cleared = &mut self.slots[slot_id as usize];
        cleared.prev_slot = NONE_SLOT;
        cleared.next_slot = NONE_SLOT;
    }

    fn push_slot_to_mru(&mut self, slot_id: u32) {
        let previous_head = self.mru_head;
        let entry = &mut self.slots[slot_id as usize];
        entry.prev_slot = NONE_SLOT;
        entry.next_slot = previous_head;
        if previous_head != NONE_SLOT {
            self.slots[previous_head as usize].prev_slot = slot_id;
        } else {
            self.lru_tail = slot_id;
        }
        self.mru_head = slot_id;
    }
}

fn validate_rectangular_rows(
    selected_blocks_by_query_row: &[&[u32]],
) -> Result<usize, SparseKvPoolError> {
    let expected_len = selected_blocks_by_query_row
        .first()
        .map_or(0, |first_row| first_row.len());
    for (row_index, row_blocks) in selected_blocks_by_query_row.iter().enumerate() {
        if row_blocks.len() != expected_len {
            return Err(SparseKvPoolError::RaggedQueryRows {
                row_index,
                actual_len: row_blocks.len(),
                expected_len,
            });
        }
    }
    Ok(expected_len)
}

fn collect_step_working_set(unique_selected_blocks: &[u32], pinned_blocks: &[u32]) -> Vec<u32> {
    let mut working_set = Vec::with_capacity(unique_selected_blocks.len() + pinned_blocks.len());
    let mut seen = HashSet::with_capacity(unique_selected_blocks.len() + pinned_blocks.len());
    for &block_id in unique_selected_blocks {
        if seen.insert(block_id) {
            working_set.push(block_id);
        }
    }
    for &block_id in pinned_blocks {
        if seen.insert(block_id) {
            working_set.push(block_id);
        }
    }
    working_set
}

fn build_physical_slot_table(
    selected_blocks_by_query_row: &[&[u32]],
    kept_blocks_per_row: usize,
    block_to_slot: &HashMap<u32, u32>,
) -> Vec<u32> {
    let mut physical_slot_table =
        Vec::with_capacity(selected_blocks_by_query_row.len() * kept_blocks_per_row);
    for row_blocks in selected_blocks_by_query_row {
        for &block_id in *row_blocks {
            let slot_id = block_to_slot[&block_id];
            physical_slot_table.push(slot_id);
        }
    }
    physical_slot_table
}
