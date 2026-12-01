//! The page of a complete layer: a table that holds every expert of its
//! layer, each in the slot of its own id (a complete layer is seated with
//! experts `0..capacity` in order).
//!
//! Such a page is laid out exactly as the router's expert ids index it, the
//! same as the pack's own expert axis, so a family can read or replace one
//! of its arrays across every expert at once (Qwen's quantization
//! sensitivity sweep does).

use engine_core::expert_paging::ExpertSlotPage;

use super::AstroExpertCache;

impl<Page: ExpertSlotPage> AstroExpertCache<Page> {
    /// The layer's page, or `None` when the layer is not held complete in
    /// expert order.
    #[must_use]
    pub fn complete_layer_page(&self, layer_index: usize, expert_capacity: usize) -> Option<&Page> {
        if !self.holds_complete_layer_in_expert_order(layer_index, expert_capacity) {
            return None;
        }
        let table = self.tables_by_layer.get(layer_index)?.as_ref()?;
        Some(&table.weights)
    }

    /// The layer's page to change in place, or `None` when the layer is not
    /// held complete in expert order.
    ///
    /// The table's byte accounting is left as it was: the caller puts back
    /// what it changes before anything is admitted.
    pub fn complete_layer_page_mut(
        &mut self,
        layer_index: usize,
        expert_capacity: usize,
    ) -> Option<&mut Page> {
        if !self.holds_complete_layer_in_expert_order(layer_index, expert_capacity) {
            return None;
        }
        let table = self.tables_by_layer.get_mut(layer_index)?.as_mut()?;
        Some(&mut table.weights)
    }

    /// Whether the layer's table holds every expert, each in the slot of its
    /// own id.
    fn holds_complete_layer_in_expert_order(
        &self,
        layer_index: usize,
        expert_capacity: usize,
    ) -> bool {
        let Some(Some(table)) = self.tables_by_layer.get(layer_index) else {
            return false;
        };
        expert_capacity > 0
            && table.slot_count() == expert_capacity
            && is_identity_slot_order(&table.expert_id_by_slot)
    }
}

/// Pure: whether every slot holds the expert whose id is its slot number.
fn is_identity_slot_order(expert_id_by_slot: &[Option<usize>]) -> bool {
    expert_id_by_slot
        .iter()
        .enumerate()
        .all(|(slot, expert_id)| *expert_id == Some(slot))
}

#[cfg(test)]
#[path = "complete_layer_page_tests.rs"]
mod complete_layer_page_tests;
