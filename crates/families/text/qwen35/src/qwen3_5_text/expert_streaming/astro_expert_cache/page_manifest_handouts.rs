//! What the table hands Qwen's forwards: its arrays with a page manifest of
//! Qwen's own, made from the table's family-neutral slot map.

use engine_core::expert_paging::QuantizedExpertPageManifest;

use astro_expert_cache::TableSlotMap;

use super::AstroExpertCache;
use crate::qwen3_5_text::expert_streaming::expert_pager::Qwen3_5PagedExpertWeights;

/// A layer's table prepared for a lookup that assumes every routed expert is
/// held, with the mask that tells whether the assumption was right.
#[derive(Debug)]
pub struct OptimisticTablePage {
    pub weights: Qwen3_5PagedExpertWeights,
    pub manifest: QuantizedExpertPageManifest,
    /// One for every expert the table does not hold; `None` when it holds
    /// the whole layer and so cannot miss.
    pub missing_expert_mask: Option<Vec<u32>>,
}

/// A table is not read from pack files, so its manifest names no sources.
fn page_manifest(slot_map: TableSlotMap) -> QuantizedExpertPageManifest {
    QuantizedExpertPageManifest {
        expert_ids: slot_map.held_expert_ids,
        page_slot_by_global_expert_id: slot_map.slot_by_expert_id,
        source_manifests: Vec::new(),
        payload_byte_count: slot_map.payload_bytes,
    }
}

/// The table's two hand-outs, each with a slot-indexed manifest.
pub trait PageManifestHandouts {
    /// `full_coverage_table` with a slot-indexed manifest: the gather path
    /// (the decode dispatch in `forward.rs`) uses slot ids derived from
    /// `page_slot_by_global_expert_id`.
    #[must_use]
    fn full_coverage_page(
        &self,
        layer_index: usize,
        expert_ids: &[usize],
        expert_capacity: usize,
    ) -> Option<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest)>;

    /// `optimistic_table` with a slot-indexed manifest.
    #[must_use]
    fn optimistic_table_page(
        &self,
        layer_index: usize,
        expert_capacity: usize,
    ) -> Option<OptimisticTablePage>;
}

impl PageManifestHandouts for AstroExpertCache {
    fn full_coverage_page(
        &self,
        layer_index: usize,
        expert_ids: &[usize],
        expert_capacity: usize,
    ) -> Option<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest)> {
        let (weights, slot_map) =
            self.full_coverage_table(layer_index, expert_ids, expert_capacity)?;
        Some((weights, page_manifest(slot_map)))
    }

    fn optimistic_table_page(
        &self,
        layer_index: usize,
        expert_capacity: usize,
    ) -> Option<OptimisticTablePage> {
        let optimistic_table = self.optimistic_table(layer_index, expert_capacity)?;
        Some(OptimisticTablePage {
            weights: optimistic_table.weights,
            manifest: page_manifest(optimistic_table.slot_map),
            missing_expert_mask: optimistic_table.missing_expert_mask,
        })
    }
}
