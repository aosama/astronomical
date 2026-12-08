//! Shared value types and typed errors for the global cross-layer exact-LRU
//! sparse `astro_decoder_state_cache` pool.

use thiserror::Error;

/// Unique identity of one completed sparse KV block inside the global pool.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SparseKvBlockKey {
    /// Monotonic request generation for O(1) bulk invalidation when a request
    /// finishes or is cancelled.
    pub request_generation: u64,
    /// Sparse full-attention decoder layer index.
    pub layer_index: u16,
    /// Logical complete-block index (`token_position / tokens_per_block`).
    pub block_id: u32,
}

/// One cold block miss that must be read from storage and written into
/// `physical_slot_id` before paged sparse SDPA reads that slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ColdBlockFetch {
    pub block_key: SparseKvBlockKey,
    pub physical_slot_id: u32,
}

/// Deduplicated logical block selections collapsed across all query rows in
/// one step (e.g. multi-row MTP or draft-tree verification).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeduplicatedBlockSelection {
    /// Unique logical block IDs in deterministic first-seen order.
    pub unique_block_ids: Vec<u32>,
    /// Raw number of `(query_row, kept_position)` entries before deduplication.
    pub raw_selection_count: usize,
    /// Number of redundant selections eliminated across query rows.
    pub deduplicated_selection_count: usize,
}

/// Result of planning one sparse full-attention layer step against the global
/// cross-layer exact-LRU pool.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlannedLayerSlots {
    /// Physical pool slot IDs matching the exact `[query_rows][kept_per_row]`
    /// shape of the layer's logical `kept_blocks`, flattened row-major.
    pub physical_slot_table: Vec<u32>,
    pub query_row_count: usize,
    pub kept_blocks_per_row: usize,
    /// Cold blocks absent from the pool that must be hydrated from SSD into
    /// their reserved `physical_slot_id` before executing attention.
    pub misses: Vec<ColdBlockFetch>,
    /// Number of unique block accesses in this step satisfied from the pool.
    pub unique_hit_count: usize,
    /// Number of redundant block selections collapsed across query rows.
    pub deduplicated_selection_count: usize,
}

/// Cumulative residency and hit/miss counters across all layers sharing one
/// [`super::SparseKvPoolIndex`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SparseKvPoolStats {
    pub raw_selection_count: u64,
    pub unique_access_count: u64,
    pub deduplicated_selection_count: u64,
    pub hit_count: u64,
    pub miss_count: u64,
    pub eviction_count: u64,
    pub invalidated_reclaim_count: u64,
}

impl SparseKvPoolStats {
    /// Fraction of unique block accesses served directly from unified memory.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        if self.unique_access_count == 0 {
            return 0.0;
        }
        self.hit_count as f64 / self.unique_access_count as f64
    }
}

/// Typed errors returned by the global sparse KV pool index and slab owner.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SparseKvPoolError {
    #[error("sparse KV pool capacity must be positive")]
    ZeroPoolCapacity,
    #[error("request generation {request_generation} is not active")]
    InactiveRequestGeneration { request_generation: u64 },
    #[error(
        "step working set ({required_slots} unique blocks) exceeds global pool capacity ({pool_capacity_slots} slots)"
    )]
    WorkingSetExceedsPoolCapacity {
        required_slots: usize,
        pool_capacity_slots: usize,
    },
    #[error(
        "ragged query rows in kept_blocks: row {row_index} has {actual_len} blocks, expected {expected_len}"
    )]
    RaggedQueryRows {
        row_index: usize,
        actual_len: usize,
        expected_len: usize,
    },
    #[error(
        "physical slot {physical_slot_id} is out of bounds for pool capacity {pool_capacity_slots}"
    )]
    SlotOutOfBounds {
        physical_slot_id: u32,
        pool_capacity_slots: usize,
    },
    #[error(
        "hydrated block slice count ({slice_count}) does not match miss fetch count ({fetch_count})"
    )]
    FetchSliceCountMismatch {
        fetch_count: usize,
        slice_count: usize,
    },
    #[error(
        "hydrated block payload length ({actual_bytes} bytes) does not match expected block size ({expected_bytes} bytes)"
    )]
    PayloadSizeMismatch {
        actual_bytes: usize,
        expected_bytes: usize,
    },
    #[error("invalid sparse KV slab geometry: {description}")]
    InvalidSlabGeometry { description: &'static str },
    #[error("MLX slab operation failed during {operation}: {description}")]
    MlxSlabFailure {
        operation: &'static str,
        description: String,
    },
}
