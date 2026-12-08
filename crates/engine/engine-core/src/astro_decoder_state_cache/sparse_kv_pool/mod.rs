//! Global cross-layer exact-LRU sparse `astro_decoder_state_cache` pool
//! (Design 2, issue #3076).
//!
//! Separates pure slot indexing / exact-LRU eviction / draft-row deduplication
//! (`index`) from pre-allocated unified-memory MLX pool slabs (`slabs`), so
//! slot planning compiles and tests without a GPU while MLX slabs update
//! evicted slots in place with zero `mlx_buffer_cache` growth.

mod index;
mod lookahead_ring;
#[cfg(feature = "direct-mlx")]
mod slabs;
mod types;

#[cfg(test)]
mod tests;

pub use index::{SparseKvPoolIndex, deduplicate_selected_blocks};
pub use lookahead_ring::{
    LookaheadLayerRequest, LookaheadReadRingError, LookaheadSparseReadRing,
    LookaheadStepCompletion, PreparedSparseLayerReadSet,
};
#[cfg(feature = "direct-mlx")]
pub use slabs::{SparseKvPoolSlabs, SparseKvSlabLayout};
pub use types::{
    ColdBlockFetch, DeduplicatedBlockSelection, PlannedLayerSlots, SparseKvBlockKey,
    SparseKvPoolError, SparseKvPoolStats,
};
