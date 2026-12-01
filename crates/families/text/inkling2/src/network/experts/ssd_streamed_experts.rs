//! Experts kept on the SSD, with the ones in use held in the
//! `astro_expert_cache`: for a memory limit too small to hold every expert.
//!
//! A layer's route is read on the host, the experts it names that the
//! layer's table lacks are read from the pack and offered to the table,
//! and the forward multiplies from the table. When the table cannot hold
//! everything a chunk routed to (a prompt chunk can route to most of a
//! layer), the chunk is served from a page of exactly its experts, read for
//! that chunk alone and let go after it.
//!
//! Reading the route on the host evaluates everything before it, which is
//! also what makes changing a table safe: no graph still to run reads the
//! slots an insert overwrites. That holds for a looped core as for any
//! layer, because a later pass's route depends on every earlier pass.

use std::cell::{Cell, RefCell};

use astro_expert_cache::AstroExpertCache;
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::expert_pack_sources::{LayerExpertSources, expert_beyond_layer};
use super::expert_page::ExpertPage;
use super::expert_store::{ExpertStore, LocatedExperts};
use crate::network::forward_error;

pub(crate) struct SsdStreamedExperts {
    layers: Vec<LayerExpertSources>,
    /// Behind a cell because locating experts changes which are held, and
    /// the forward that asks only reads the model.
    held_experts: RefCell<AstroExpertCache<ExpertPage>>,
    /// What the tables may hold, which moves with the memory limit and with
    /// what each request needs beside them.
    held_expert_bytes: Cell<u64>,
}

impl SsdStreamedExperts {
    /// A store whose tables may hold `held_expert_bytes` across all layers.
    pub(crate) fn new(layers: Vec<LayerExpertSources>, held_expert_bytes: u64) -> Self {
        let mut held_experts = AstroExpertCache::new(layers.len());
        held_experts.set_capacity(held_expert_bytes);
        Self {
            layers,
            held_experts: RefCell::new(held_experts),
            held_expert_bytes: Cell::new(held_expert_bytes),
        }
    }

    /// The slots a layer's table grows to: as many as every layer could
    /// have at once under what the tables may hold, and at least one.
    fn slots_per_layer(&self) -> usize {
        let mut bytes_of_a_slot_in_every_layer = 0_u64;
        let mut largest_expert_count = 1_usize;
        for layer in &self.layers {
            bytes_of_a_slot_in_every_layer =
                bytes_of_a_slot_in_every_layer.saturating_add(layer.bytes_per_expert);
            largest_expert_count = largest_expert_count.max(layer.expert_count);
        }
        let affordable_slots = self
            .held_expert_bytes
            .get()
            .checked_div(bytes_of_a_slot_in_every_layer)
            .unwrap_or(0);
        usize::try_from(affordable_slots)
            .unwrap_or(usize::MAX)
            .clamp(1, largest_expert_count)
    }
}

/// The distinct experts a route names, ascending.
fn distinct_routed_expert_ids(
    routed_expert_ids: &[usize],
    expert_count: usize,
) -> Result<Vec<usize>, MlxRuntimeError> {
    let mut distinct_expert_ids = routed_expert_ids.to_vec();
    distinct_expert_ids.sort_unstable();
    distinct_expert_ids.dedup();
    match distinct_expert_ids.last() {
        Some(&largest_expert_id) if largest_expert_id >= expert_count => Err(expert_beyond_layer()),
        _ => Ok(distinct_expert_ids),
    }
}

/// Each expert's row in a page that holds `page_expert_ids` in that order.
fn rows_in_page(page_expert_ids: &[usize], expert_count: usize) -> Vec<u32> {
    let mut row_by_expert_id = vec![0_u32; expert_count];
    for (page_row, &expert_id) in page_expert_ids.iter().enumerate() {
        row_by_expert_id[expert_id] = u32::try_from(page_row).unwrap_or(0);
    }
    row_by_expert_id
}

impl SsdStreamedExperts {
    /// Reads the experts the layer's table lacks and offers them to it.
    fn offer_missing_experts(
        &self,
        runtime: &MlxRuntime,
        layer: usize,
        layer_sources: &LayerExpertSources,
        distinct_expert_ids: &[usize],
    ) -> Result<(), MlxRuntimeError> {
        let mut held_experts = self.held_experts.borrow_mut();
        let missing_expert_ids = held_experts
            .routed_expert_coverage(layer, distinct_expert_ids)
            .missing_expert_ids;
        if missing_expert_ids.is_empty() {
            return Ok(());
        }
        let missing_page = layer_sources.read_page(runtime, &missing_expert_ids)?;
        held_experts.queue_pending_routed_expert_insert(
            layer,
            &missing_expert_ids,
            &missing_page,
            self.slots_per_layer(),
        )?;
        held_experts.flush_pending_inserts(runtime)?;
        held_experts.record_disk_load(missing_expert_ids.len(), 1);
        Ok(())
    }

    /// The page a chunk multiplies from and each expert's row in it: the
    /// layer's table when it holds every routed expert, else a page read
    /// for this chunk alone.
    fn page_holding(
        &self,
        runtime: &MlxRuntime,
        layer: usize,
        layer_sources: &LayerExpertSources,
        distinct_expert_ids: &[usize],
    ) -> Result<(ExpertPage, Vec<u32>), MlxRuntimeError> {
        let covering_table = self.held_experts.borrow().full_coverage_table(
            layer,
            distinct_expert_ids,
            layer_sources.expert_count,
        );
        match covering_table {
            Some((table_page, table_slot_map)) => {
                Ok((table_page, table_slot_map.slot_by_expert_id))
            }
            None => Ok((
                layer_sources.read_page(runtime, distinct_expert_ids)?,
                rows_in_page(distinct_expert_ids, layer_sources.expert_count),
            )),
        }
    }
}

impl ExpertStore for SsdStreamedExperts {
    fn locate(
        &self,
        runtime: &MlxRuntime,
        layer: usize,
        expert_indices: &MlxArray,
    ) -> Result<LocatedExperts, MlxRuntimeError> {
        let layer_sources = self
            .layers
            .get(layer)
            .ok_or_else(|| forward_error("a layer has no experts in the store"))?;
        runtime.evaluate_arrays(&[expert_indices])?;
        let mut routed_expert_ids = Vec::new();
        for routed_expert_id in expert_indices.to_vec_u32()? {
            routed_expert_ids.push(routed_expert_id as usize);
        }
        let distinct_expert_ids =
            distinct_routed_expert_ids(&routed_expert_ids, layer_sources.expert_count)?;
        self.held_experts.borrow_mut().record_expert_demand(
            layer,
            layer_sources.expert_count,
            &routed_expert_ids,
        );
        self.offer_missing_experts(runtime, layer, layer_sources, &distinct_expert_ids)?;
        let (page, row_by_expert_id) =
            self.page_holding(runtime, layer, layer_sources, &distinct_expert_ids)?;
        self.held_experts
            .borrow_mut()
            .record_routed_reads(layer, &distinct_expert_ids);
        let row_by_expert_id = MlxArray::from_u32(
            &row_by_expert_id,
            &[i32::try_from(row_by_expert_id.len())
                .map_err(|_| forward_error("a layer has more experts than MLX can index"))?],
        )?;
        Ok(LocatedExperts {
            table_rows: runtime.take_axis(&row_by_expert_id, expert_indices, 0)?,
            page,
        })
    }

    /// Nothing is held before the first request: tables fill as routes ask.
    fn held_arrays(&self, _layer: usize) -> Vec<&MlxArray> {
        Vec::new()
    }

    fn complete_payload_bytes(&self) -> u64 {
        let mut payload_bytes = 0_u64;
        for layer in &self.layers {
            payload_bytes = payload_bytes.saturating_add(layer.complete_payload_bytes());
        }
        payload_bytes
    }

    fn largest_layer_payload_bytes(&self) -> u64 {
        let mut largest_layer_bytes = 0_u64;
        for layer in &self.layers {
            largest_layer_bytes = largest_layer_bytes.max(layer.complete_payload_bytes());
        }
        largest_layer_bytes
    }

    fn held_payload_bytes(&self) -> u64 {
        self.held_experts
            .borrow()
            .statistics()
            .resident_payload_byte_count
    }

    /// The experts used most stay: a table over its share is rebuilt
    /// holding those, never dropped whole in the middle of a conversation.
    fn hold_at_most(
        &self,
        runtime: &MlxRuntime,
        held_expert_bytes: u64,
    ) -> Result<(), MlxRuntimeError> {
        self.held_expert_bytes.set(held_expert_bytes);
        self.held_experts
            .borrow_mut()
            .set_capacity_keeping_hot_experts(runtime, held_expert_bytes);
        Ok(())
    }
}
