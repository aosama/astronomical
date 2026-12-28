//! Ledger budget policy for SSD-backed offloaded sparse
//! `astro_decoder_state_cache` pools (Design 2, issue #3076).
//!
//! At long contexts, append-only full-attention key/value slabs grow linearly
//! and crowd out `astro_expert_cache` even though sparse attention reads only
//! a bounded Top-k subset of blocks per step. This policy decides whether
//! sparse full-attention layers remain in full retention or switch to a
//! bounded global cross-layer exact-LRU pool backed by 4 KiB-aligned cold
//! blocks on SSD, while preserving at least `2 * worst_case_in_flight_working_set`
//! slots so LRU eviction never touches an active slot.

use thiserror::Error;

/// Minimum slot headroom multiplier above the worst-case in-flight working set
/// so exact-LRU eviction never contends with slots pinned by active steps.
pub const MINIMUM_WORKING_SET_HEADROOM_MULTIPLIER: u32 = 2;

/// Static geometry and projected demand for sparse full-attention KV blocks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SparseKvOffloadGeometry {
    /// Number of sparse full-attention layers sharing the global pool.
    pub sparse_layer_count: u32,
    /// Exact byte size of one physical block slot across K and V (for example,
    /// `8,192 B` for 4 BF16 tokens × 2 KV heads × 256 head dim × K+V).
    pub block_payload_bytes: u64,
    /// Total completed KV blocks projected across all sparse layers for the
    /// target sequence length (`sparse_layer_count * blocks_per_layer`).
    pub projected_total_blocks: u64,
    /// Maximum unique blocks pinned simultaneously in flight during one step
    /// (for example, `selected_block_count` per active query row or layer).
    pub worst_case_in_flight_working_set_blocks: u32,
    /// Pinned per-layer tail/sink bytes that always stay resident in unified
    /// memory alongside the global pool.
    pub pinned_tail_and_sink_bytes: u64,
}

/// Memory budget inputs supplied by the memory ledger when sizing sparse KV
/// retention against `astro_expert_cache` preservation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SparseKvOffloadBudgetInputs {
    /// Total MLX memory limit in bytes.
    pub limit_bytes: u64,
    /// Bytes already claimed by fixed core weights, non-sparse context state,
    /// `mlx_working_buffers`, `mlx_buffer_cache`, leases, and safety margin.
    pub non_sparse_committed_bytes: u64,
    /// Total streamable model weights that could be held in `astro_expert_cache`.
    pub streamable_weight_bytes: u64,
    /// Desired minimum room to preserve for `astro_expert_cache` before
    /// retaining cold sparse KV blocks in unified memory.
    pub expert_cache_floor_bytes: u64,
    /// Optional upper bound on total offloaded sparse KV memory (`pool_bytes +
    /// pinned_tail_and_sink_bytes`) once offload activates. Without this cap,
    /// a model whose `streamable_weight_bytes` fits below `total_headroom_bytes`
    /// hands all surplus headroom to the pool slabs, causing multi-GB transient
    /// allocations while full-history KV slabs are still resident (#3604).
    pub maximum_offloaded_pool_bytes: Option<u64>,
    /// Sparse full-attention geometry and projected sequence demand.
    pub geometry: SparseKvOffloadGeometry,
}

/// Retention mode chosen for sparse full-attention `astro_decoder_state_cache`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SparseKvRetentionMode {
    /// Full historical KV fits without pushing `astro_expert_cache` below its
    /// configured floor, so append-only full retention stays active.
    FullRetention { full_history_bytes: u64 },
    /// Cold historical KV blocks offload to SSD while hot blocks share a
    /// bounded global cross-layer exact-LRU pool in unified memory.
    OffloadedGlobalPool {
        pool_slot_count: u32,
        pool_bytes: u64,
        pinned_tail_and_sink_bytes: u64,
        total_sparse_decoder_state_bytes: u64,
        projected_saved_bytes: u64,
        preserved_expert_cache_bytes: u64,
    },
}

/// Typed validation and sizing errors for [`plan_sparse_kv_offload_budget`].
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SparseKvOffloadBudgetError {
    #[error("sparse layer count must be positive")]
    ZeroSparseLayerCount,
    #[error("block payload size must be positive")]
    ZeroBlockPayloadBytes,
    #[error("worst-case in-flight working set must be positive")]
    ZeroWorkingSetBlocks,
    #[error(
        "available sparse KV budget ({available_bytes} bytes) is below mandatory working-set floor ({required_floor_bytes} bytes)"
    )]
    BudgetBelowWorkingSetFloor {
        available_bytes: u64,
        required_floor_bytes: u64,
    },
}

impl SparseKvOffloadGeometry {
    /// Minimum pool slots required (`2 * worst_case_in_flight_working_set_blocks`).
    #[must_use]
    pub const fn minimum_pool_slot_count(&self) -> u32 {
        self.worst_case_in_flight_working_set_blocks
            .saturating_mul(MINIMUM_WORKING_SET_HEADROOM_MULTIPLIER)
    }

    /// Projected unified-memory bytes if all sparse historical blocks remain
    /// resident without SSD offloading.
    #[must_use]
    pub const fn full_history_bytes(&self) -> u64 {
        self.projected_total_blocks
            .saturating_mul(self.block_payload_bytes)
            .saturating_add(self.pinned_tail_and_sink_bytes)
    }

    /// Minimum unified-memory bytes required for the offloaded pool plus pinned
    /// tail/sink slabs.
    #[must_use]
    pub const fn minimum_offloaded_bytes(&self) -> u64 {
        (self.minimum_pool_slot_count() as u64)
            .saturating_mul(self.block_payload_bytes)
            .saturating_add(self.pinned_tail_and_sink_bytes)
    }
}

/// Decides between full sparse KV retention and a bounded global cross-layer
/// exact-LRU pool under the `astro_decoder_state_cache` memory account.
pub fn plan_sparse_kv_offload_budget(
    budget_inputs: SparseKvOffloadBudgetInputs,
) -> Result<SparseKvRetentionMode, SparseKvOffloadBudgetError> {
    let geometry = budget_inputs.geometry;
    validate_sparse_kv_geometry(geometry)?;

    let full_history_bytes = geometry.full_history_bytes();
    let total_headroom_bytes = budget_inputs
        .limit_bytes
        .saturating_sub(budget_inputs.non_sparse_committed_bytes);
    let effective_expert_floor_bytes = budget_inputs
        .expert_cache_floor_bytes
        .min(budget_inputs.streamable_weight_bytes);
    let expert_room_with_full_history = total_headroom_bytes.saturating_sub(full_history_bytes);

    if expert_room_with_full_history >= effective_expert_floor_bytes {
        return Ok(SparseKvRetentionMode::FullRetention { full_history_bytes });
    }

    let headroom_above_experts_bytes =
        total_headroom_bytes.saturating_sub(effective_expert_floor_bytes);
    let required_floor_bytes = geometry.minimum_offloaded_bytes();
    if headroom_above_experts_bytes < required_floor_bytes {
        return Err(SparseKvOffloadBudgetError::BudgetBelowWorkingSetFloor {
            available_bytes: headroom_above_experts_bytes,
            required_floor_bytes,
        });
    }
    let max_sparse_budget_bytes = match budget_inputs.maximum_offloaded_pool_bytes {
        Some(pool_cap_bytes) => {
            headroom_above_experts_bytes.min(pool_cap_bytes.max(required_floor_bytes))
        }
        None => headroom_above_experts_bytes,
    };

    let pool_budget_bytes =
        max_sparse_budget_bytes.saturating_sub(geometry.pinned_tail_and_sink_bytes);
    let affordable_slots = pool_budget_bytes / geometry.block_payload_bytes;
    let capped_slots = affordable_slots.min(geometry.projected_total_blocks);
    let pool_slot_count = u32::try_from(capped_slots)
        .unwrap_or(u32::MAX)
        .max(geometry.minimum_pool_slot_count());

    if u64::from(pool_slot_count) >= geometry.projected_total_blocks {
        return Ok(SparseKvRetentionMode::FullRetention { full_history_bytes });
    }

    let pool_bytes = u64::from(pool_slot_count).saturating_mul(geometry.block_payload_bytes);
    let total_sparse_decoder_state_bytes =
        pool_bytes.saturating_add(geometry.pinned_tail_and_sink_bytes);
    let projected_saved_bytes = full_history_bytes.saturating_sub(total_sparse_decoder_state_bytes);
    let preserved_expert_cache_bytes = total_headroom_bytes
        .saturating_sub(total_sparse_decoder_state_bytes)
        .min(budget_inputs.streamable_weight_bytes);

    Ok(SparseKvRetentionMode::OffloadedGlobalPool {
        pool_slot_count,
        pool_bytes,
        pinned_tail_and_sink_bytes: geometry.pinned_tail_and_sink_bytes,
        total_sparse_decoder_state_bytes,
        projected_saved_bytes,
        preserved_expert_cache_bytes,
    })
}

fn validate_sparse_kv_geometry(
    geometry: SparseKvOffloadGeometry,
) -> Result<(), SparseKvOffloadBudgetError> {
    if geometry.sparse_layer_count == 0 {
        return Err(SparseKvOffloadBudgetError::ZeroSparseLayerCount);
    }
    if geometry.block_payload_bytes == 0 {
        return Err(SparseKvOffloadBudgetError::ZeroBlockPayloadBytes);
    }
    if geometry.worst_case_in_flight_working_set_blocks == 0 {
        return Err(SparseKvOffloadBudgetError::ZeroWorkingSetBlocks);
    }
    Ok(())
}

#[cfg(test)]
#[path = "sparse_kv_offload_tests.rs"]
mod tests;
