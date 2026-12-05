//! What a layer's table hands a forward: its arrays, and where each expert
//! is in them.
//!
//! The table knows slots and expert ids and nothing of how a family lays a
//! page out, so what it hands out is a slot map; a family wraps that into
//! whatever its forward reads (Qwen wraps it into its page manifest).

use engine_core::expert_paging::ExpertSlotPage;

use super::slot_writes::RetainedReferenceOk;
use super::{AstroExpertCache, ExpertSlotTable};

/// Where each expert of a layer is in that layer's table.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TableSlotMap {
    /// The experts the table holds, ascending.
    pub held_expert_ids: Vec<usize>,
    /// One entry per expert of the layer: its slot. What stands for an
    /// expert the table does not hold depends on the hand-out that made the
    /// map.
    pub slot_by_expert_id: Vec<u32>,
    pub payload_bytes: u64,
}

/// A layer's table prepared for a lookup that assumes every routed expert is
/// held, with the mask that tells whether the assumption was right.
#[derive(Debug)]
pub struct OptimisticTable<Page> {
    pub weights: Page,
    /// Experts the table does not hold are pointed at slot zero, so a
    /// gather stays in bounds.
    pub slot_map: TableSlotMap,
    /// One for every expert the table does not hold; `None` when it holds
    /// the whole layer and so cannot miss.
    pub missing_expert_mask: Option<Vec<u32>>,
}

/// The slot of every expert of the layer, with `absent_slot` standing for
/// an expert the table does not hold (and for a slot too large to name).
fn slots_by_expert_id<Page>(
    table: &ExpertSlotTable<Page>,
    expert_capacity: usize,
    absent_slot: u32,
) -> Vec<u32> {
    let mut slot_by_expert_id = vec![absent_slot; expert_capacity];
    for (slot, expert_id) in table.expert_id_by_slot.iter().enumerate() {
        let Some(expert_id) = *expert_id else {
            continue;
        };
        if expert_id < expert_capacity {
            slot_by_expert_id[expert_id] = u32::try_from(slot).unwrap_or(absent_slot);
        }
    }
    slot_by_expert_id
}

impl<Page: ExpertSlotPage> AstroExpertCache<Page> {
    /// The layer's table and its slot map, but only when every requested
    /// expert is held: an all-or-nothing coverage contract. A single
    /// missing expert yields `None`, leaving mixed coverage to the caller.
    /// An expert the table does not hold maps to `u32::MAX`.
    #[must_use]
    pub fn full_coverage_table(
        &self,
        layer_index: usize,
        expert_ids: &[usize],
        expert_capacity: usize,
    ) -> Option<(Page, TableSlotMap)> {
        let table = self.tables_by_layer.get(layer_index)?.as_ref()?;
        if !expert_ids
            .iter()
            .all(|expert_id| table.slot_by_expert_id.contains_key(expert_id))
        {
            return None;
        }
        let slot_by_expert_id = slots_by_expert_id(table, expert_capacity, u32::MAX);
        let mut held_expert_ids: Vec<usize> = table.slot_by_expert_id.keys().copied().collect();
        held_expert_ids.sort_unstable();
        let slot_map = TableSlotMap {
            held_expert_ids,
            slot_by_expert_id,
            payload_bytes: table.payload_bytes,
        };
        Some((table.weights.retained_reference_ok(), slot_map))
    }

    /// Returns a borrow of the layer's resident table page and every
    /// `(expert_id, table_slot)` pair currently held, or `None` when the layer
    /// has no occupied table. Used by cold prefill to copy warm experts from
    /// RAM instead of re-reading them from storage.
    #[must_use]
    pub fn resident_table_entries(
        &self,
        layer_index: usize,
    ) -> Option<(&Page, Vec<(usize, usize)>)> {
        let table = self.tables_by_layer.get(layer_index)?.as_ref()?;
        if table.occupied_slot_count == 0 {
            return None;
        }
        let mut expert_slots: Vec<(usize, usize)> = table
            .slot_by_expert_id
            .iter()
            .map(|(&expert_id, &slot)| (expert_id, slot))
            .collect();
        expert_slots.sort_unstable_by_key(|&(expert_id, _)| expert_id);
        Some((&table.weights, expert_slots))
    }

    /// The layer's table for an optimistic lookup on the graphics processor,
    /// whatever part of the layer it holds, or `None` when the layer has no
    /// table or the table is empty.
    ///
    /// Experts the table does not hold are pointed at slot zero so the
    /// gather stays in bounds; what it computes for them is discarded,
    /// because the returned mask counts them and a nonzero count means the
    /// token is run again.
    #[must_use]
    pub fn optimistic_table(
        &self,
        layer_index: usize,
        expert_capacity: usize,
    ) -> Option<OptimisticTable<Page>> {
        let table = self.tables_by_layer.get(layer_index)?.as_ref()?;
        if table.occupied_slot_count == 0 {
            return None;
        }
        let slot_by_expert_id = slots_by_expert_id(table, expert_capacity, 0);
        let mut missing_expert_mask = vec![1_u32; expert_capacity];
        let mut held_expert_ids = Vec::with_capacity(table.occupied_slot_count);
        for expert_id in table.expert_id_by_slot.iter().flatten().copied() {
            if expert_id < expert_capacity {
                missing_expert_mask[expert_id] = 0;
                held_expert_ids.push(expert_id);
            }
        }
        held_expert_ids.sort_unstable();
        Some(OptimisticTable {
            weights: table.weights.retained_reference_ok(),
            slot_map: TableSlotMap {
                held_expert_ids,
                slot_by_expert_id,
                payload_bytes: table.payload_bytes,
            },
            missing_expert_mask: (table.occupied_slot_count < expert_capacity)
                .then_some(missing_expert_mask),
        })
    }
}
