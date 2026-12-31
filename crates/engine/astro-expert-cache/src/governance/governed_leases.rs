//! Lease sizing policies and slot-release helpers for [`GovernedMemory`].

use std::cell::Cell;

use memory_policy::ledger::{
    KeptWeightCapacity, LeaseId, LeasePurpose, LedgerAccounts, MemoryGovernor,
};

use super::GovernedMemory;

/// Maximum buffered workspace (`2 GB`) reserved for one streamed layer-major
/// prefill group. At ~125–187 MB per 4,096-token span (4-lane hidden states +
/// `astro_ssd_prompt_cache` boundary checkpoints), 2 GB holds ~10–16 spans
/// (~40K–64K tokens), capturing >90% of SSD weight-read amortization while
/// bounding RAM and flushing `astro_ssd_prompt_cache` blocks incrementally.
const MAXIMUM_LAYER_MAJOR_GROUP_WORKSPACE_BYTES: u64 = 2 << 30;

/// Maximum buffered workspace (`512 MiB`) for one layer-major prefill group
/// when every streamable weight is already resident in memory, drawn strictly
/// from `unassigned_bytes` so resident weights are never displaced.
const MAXIMUM_RESIDENT_LAYER_MAJOR_GROUP_WORKSPACE_BYTES: u64 = 512 << 20;

/// Maximum share of kept-weight capacity (`1/8` = 12.5%) a streamed
/// layer-major prefill group's workspace may displace beyond `unassigned_bytes`.
const LAYER_MAJOR_GROUP_CAPACITY_SHARE_DIVISOR: u64 = 8;

/// Computes the peak workspace budget allowed for one layer-major prefill
/// group.
///
/// When every streamable weight is already resident in memory, the group uses
/// only `unassigned_bytes` up to `512 MiB` (`0` when `unassigned_bytes == 0`,
/// never displacing resident weights). When weights still stream from SSD, the
/// group may use `unassigned_bytes` plus up to `1/8` of kept weight capacity,
/// capped at `2 GB`.
#[must_use]
pub const fn layer_major_group_workspace_budget_bytes(
    all_streamable_weights_are_resident: bool,
    accounts: LedgerAccounts,
) -> u64 {
    if all_streamable_weights_are_resident {
        return if accounts.unassigned_bytes < MAXIMUM_RESIDENT_LAYER_MAJOR_GROUP_WORKSPACE_BYTES {
            accounts.unassigned_bytes
        } else {
            MAXIMUM_RESIDENT_LAYER_MAJOR_GROUP_WORKSPACE_BYTES
        };
    }
    let capacity_share_bytes =
        accounts.kept_weight_capacity_bytes / LAYER_MAJOR_GROUP_CAPACITY_SHARE_DIVISOR;
    let affordable_bytes = accounts
        .unassigned_bytes
        .saturating_add(capacity_share_bytes);
    if affordable_bytes < MAXIMUM_LAYER_MAJOR_GROUP_WORKSPACE_BYTES {
        affordable_bytes
    } else {
        MAXIMUM_LAYER_MAJOR_GROUP_WORKSPACE_BYTES
    }
}

/// Minimum complete expert-layer size (`1 GB`) at which freeing one layer into
/// `mlx_buffer_cache` while reading the next layer ahead pushes total memory
/// past the ceiling into per-layer `ClearMlxBufferCacheThenAdmit` GPU drains.
const LARGE_STREAMED_LAYER_HEADROOM_THRESHOLD_BYTES: u64 = 1 << 30;

/// Maximum share of `astro_expert_cache` capacity (`1/8` = 12.5%) that prompt
/// read-ahead `mlx_buffer_cache` headroom may displace.
const PROMPT_HEADROOM_MAX_CAPACITY_SHARE_DIVISOR: u64 = 8;

/// Computes the `mlx_buffer_cache` headroom lease for a streamed complete-layer
/// prompt with giant layers (`>= 1 GB/layer`), capped at `1/8` of the initial
/// `astro_expert_cache` capacity. Returns `0` when the model fits whole in
/// memory (`stream_slot_bytes == 0`), has smaller layers, or has no spare
/// `astro_expert_cache` capacity.
#[must_use]
pub const fn prompt_read_ahead_mlx_buffer_cache_headroom_bytes(
    stream_slot_bytes: u64,
    initial_kept_weight_capacity_bytes: u64,
    mlx_working_buffer_bytes: u64,
    largest_complete_expert_layer_bytes: u64,
) -> u64 {
    if stream_slot_bytes == 0
        || initial_kept_weight_capacity_bytes == 0
        || largest_complete_expert_layer_bytes < LARGE_STREAMED_LAYER_HEADROOM_THRESHOLD_BYTES
    {
        return 0;
    }
    let max_affordable_headroom_bytes =
        initial_kept_weight_capacity_bytes / PROMPT_HEADROOM_MAX_CAPACITY_SHARE_DIVISOR;
    if mlx_working_buffer_bytes < max_affordable_headroom_bytes {
        mlx_working_buffer_bytes
    } else {
        max_affordable_headroom_bytes
    }
}

impl GovernedMemory {
    /// Returns any held lease in `lease_slot` back to `memory_governor`.
    pub fn give_back_lease_slot(
        lease_slot: &Cell<Option<LeaseId>>,
        memory_governor: &mut MemoryGovernor,
    ) {
        if let Some(held_lease) = lease_slot.take() {
            let _ = memory_governor.give_back_lease(held_lease);
        }
    }

    /// Returns every active request-scoped workspace lease back to
    /// `memory_governor`.
    pub fn give_back_all_request_leases(&self, memory_governor: &mut MemoryGovernor) {
        Self::give_back_lease_slot(&self.publication_workspace_lease, memory_governor);
        Self::give_back_lease_slot(&self.restore_workspace_lease, memory_governor);
        Self::give_back_lease_slot(&self.sparse_kv_offload_workspace_lease, memory_governor);
        Self::give_back_lease_slot(&self.layer_major_prefill_workspace_lease, memory_governor);
        Self::give_back_lease_slot(&self.visual_embeddings_workspace_lease, memory_governor);
        Self::give_back_lease_slot(
            &self.prompt_mlx_buffer_cache_headroom_lease,
            memory_governor,
        );
    }

    /// Leases one prompt step's `mlx_working_buffers` as `mlx_buffer_cache`
    /// headroom while a streamed complete-layer prompt with giant layers
    /// (`>= 1 GB/layer`) runs async read-ahead.
    pub fn lease_prompt_read_ahead_mlx_buffer_cache_headroom(
        &self,
        memory_governor: &mut MemoryGovernor,
        initial_capacity: KeptWeightCapacity,
        largest_complete_expert_layer_bytes: u64,
    ) -> KeptWeightCapacity {
        let accounts = memory_governor.accounts();
        let headroom_bytes = prompt_read_ahead_mlx_buffer_cache_headroom_bytes(
            accounts.stream_slot_bytes,
            initial_capacity.bytes(),
            accounts.mlx_working_buffer_bytes,
            largest_complete_expert_layer_bytes,
        );
        if headroom_bytes == 0 {
            return initial_capacity;
        }
        let (headroom_lease, updated_capacity) = memory_governor.grant_lease(
            LeasePurpose::PromptReadAheadMlxBufferCacheHeadroom,
            headroom_bytes,
        );
        self.prompt_mlx_buffer_cache_headroom_lease
            .set(Some(headroom_lease));
        updated_capacity
    }
}
