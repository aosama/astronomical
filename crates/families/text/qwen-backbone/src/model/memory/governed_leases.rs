//! Room the memory governor leases for unusual needs, and stored state that
//! grows outside a measured step (issue #2221).
//!
//! A lease is room taken out of the kept-weight capacity for as long as
//! something temporary needs it: snapshots waiting to be written to the
//! `astro_ssd_prompt_cache`, blocks read back from it. Granting one lowers the
//! capacity, the kept weights give back what that displaces, and giving the
//! lease back raises the capacity again.

use memory_policy::ledger::{LeaseId, LeasePurpose, LedgerAccounts, MemoryGovernor};

use crate::model::Qwen3_5Model;

/// Maximum buffered workspace (`2 GB`) reserved for one streamed layer-major
/// prefill group. At ~125–187 MB per 4,096-token Qwen4 span (4-lane hidden
/// states + `astro_ssd_prompt_cache` boundary checkpoints), 2 GB holds ~10–16
/// spans (~40K–64K tokens), capturing >90% of SSD weight-read amortization
/// while bounding RAM and flushing `astro_ssd_prompt_cache` blocks incrementally.
const MAXIMUM_LAYER_MAJOR_GROUP_WORKSPACE_BYTES: u64 = 2 << 30;

/// Maximum buffered workspace (`512 MiB`) for one layer-major prefill group
/// when every streamable weight is already resident in memory, drawn strictly
/// from `unassigned_bytes` so resident weights are never displaced. Keeps
/// everyday multi-span coding prompts (5K–16K tokens, ~50–260 MiB) in one
/// uninterrupted group without mid-prefill `mlx_buffer_cache` clears or
/// multi-chunk DFlash2 tap concatenations, while still bounding 100K+ prompts
/// (`#3631`) for progressive `astro_ssd_prompt_cache` flushing and OOM safety.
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
pub(in crate::model) const fn layer_major_group_workspace_budget_bytes(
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
/// Smaller layers (e.g. 0.46–0.80 GB on 35B/122B) fit without draining, so
/// leasing prompt headroom there only evicts warm tables and slows decode.
const LARGE_STREAMED_LAYER_HEADROOM_THRESHOLD_BYTES: u64 = 1 << 30;

/// Maximum share of `astro_expert_cache` capacity (`1/8` = 12.5%) that prompt
/// read-ahead `mlx_buffer_cache` headroom may displace, preventing tight
/// memory limits from evicting a large fraction of warm tables before prefill.
const PROMPT_HEADROOM_MAX_CAPACITY_SHARE_DIVISOR: u64 = 8;

/// Computes the `mlx_buffer_cache` headroom lease for a streamed complete-layer
/// prompt with giant layers (`>= 1 GB/layer`), capped at `1/8` of the initial
/// `astro_expert_cache` capacity. Returns `0` when the model fits whole in
/// memory (`stream_slot_bytes == 0`), has smaller layers, or has no spare
/// `astro_expert_cache` capacity.
pub(in crate::model) const fn prompt_read_ahead_mlx_buffer_cache_headroom_bytes(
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

impl Qwen3_5Model {
    /// Publishing astro SSD prompt cache blocks needs `workspace_bytes` more than is
    /// free. Leases them until the next forward completes, has the astro expert cache
    /// give back that much, and returns the allocator's freed buffers to
    /// the system so the retry finds the room.
    pub fn govern_publication_workspace(
        &self,
        workspace_bytes: u64,
    ) -> Result<(), crate::InferenceEngineError> {
        let capacity = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return Ok(());
            };
            if let Some(earlier_lease) = self.governed_memory.publication_workspace_lease.take() {
                let _ = memory_governor.give_back_lease(earlier_lease);
            }
            let effective_lease_bytes = memory_governor.reclaim_lease_bytes_for(workspace_bytes);
            let (publication_lease, capacity) = memory_governor.grant_lease(
                LeasePurpose::AstroSsdPromptCachePublication,
                effective_lease_bytes,
            );
            self.governed_memory
                .publication_workspace_lease
                .set(Some(publication_lease));
            capacity
        };
        self.apply_kept_weight_capacity(capacity);
        self.runtime()
            .synchronize_gpu_stream_and_clear_mlx_buffer_cache()
            .map_err(text_generation::engine_errors::fatal_runtime_error)
    }

    /// Gives back any publication workspace lease as soon as block publication
    /// has copied its tensors to host memory and dropped the MLX arrays.
    pub fn govern_publication_workspace_end(&self) {
        self.release_workspace_lease(&self.governed_memory.publication_workspace_lease);
    }

    /// A forward measured layer by layer still ends the publication its
    /// workspace lease covered.
    pub(in crate::model) fn give_back_publication_workspace_after_forward(&self) {
        let capacity = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return;
            };
            self.give_back_publication_workspace(memory_governor);
            memory_governor.kept_weight_capacity()
        };
        self.apply_kept_weight_capacity(capacity);
    }

    /// Gives a publication lease back once the work it covered is over.
    pub(in crate::model) fn give_back_publication_workspace(
        &self,
        memory_governor: &mut MemoryGovernor,
    ) {
        if let Some(publication_lease) = self.governed_memory.publication_workspace_lease.take() {
            let _ = memory_governor.give_back_lease(publication_lease);
        }
    }

    /// Blocks read back from the `astro_ssd_prompt_cache` need `workspace_bytes` while
    /// they are loaded, beside the stored state they become. Leases that
    /// room until the restore is over and returns the kept weight bytes
    /// given back for it.
    pub fn govern_restore_workspace(&self, workspace_bytes: u64) -> u64 {
        self.grant_workspace_lease(
            &self.governed_memory.restore_workspace_lease,
            LeasePurpose::AstroSsdPromptCacheRestore,
            workspace_bytes,
            false,
        )
    }

    /// The restore is over, whether it succeeded or not: its room goes back.
    pub fn govern_restore_workspace_end(&self) {
        self.release_workspace_lease(&self.governed_memory.restore_workspace_lease);
    }

    /// Leases room for bounded sparse KV offload pool slabs while full-history
    /// slabs are drained to SSD and always flushes `mlx_buffer_cache` before
    /// allocation so freed prefill buffers do not trip the MLX ceiling (#3604).
    pub fn govern_sparse_kv_offload_workspace(&self, pool_allocation_bytes: u64) -> u64 {
        self.grant_workspace_lease(
            &self.governed_memory.sparse_kv_offload_workspace_lease,
            LeasePurpose::SparseKvOffload,
            pool_allocation_bytes,
            true,
        )
    }

    /// Releases the sparse KV offload workspace lease on both success and failure.
    pub fn govern_sparse_kv_offload_workspace_end(&self) {
        self.release_workspace_lease(&self.governed_memory.sparse_kv_offload_workspace_lease);
    }

    /// Peak workspace budget allowed for the next layer-major prefill group,
    /// or `None` before the memory governor has opened.
    #[must_use]
    pub fn layer_major_group_workspace_budget_bytes(&self) -> Option<u64> {
        let accounts = self.governed_memory.governor.borrow().as_ref()?.accounts();
        Some(layer_major_group_workspace_budget_bytes(
            self.all_streamable_weights_are_resident(),
            accounts,
        ))
    }

    /// Reserves peak buffered hidden-state and `astro_ssd_prompt_cache`
    /// boundary-checkpoint room for an in-flight layer-major prefill group
    /// before its spans are embedded.
    pub fn govern_layer_major_prefill_workspace(&self, peak_workspace_bytes: u64) {
        if peak_workspace_bytes == 0 {
            self.govern_layer_major_prefill_workspace_end();
            return;
        }
        let _ = self.grant_workspace_lease(
            &self.governed_memory.layer_major_prefill_workspace_lease,
            LeasePurpose::LayerMajorPrefillWorkspace,
            peak_workspace_bytes,
            false,
        );
    }

    /// Releases the layer-major prefill group workspace lease once the group's
    /// hidden states and boundary checkpoints have been dropped or aborted.
    pub fn govern_layer_major_prefill_workspace_end(&self) {
        self.release_workspace_lease(&self.governed_memory.layer_major_prefill_workspace_lease);
    }

    /// Synchronizes the governed lease for live visual embeddings held across
    /// active requests during prefill; releases the lease when `total_bytes`
    /// reaches zero.
    pub fn govern_visual_embeddings_workspace(&self, total_visual_embedding_bytes: u64) {
        if total_visual_embedding_bytes == 0 {
            self.release_workspace_lease(&self.governed_memory.visual_embeddings_workspace_lease);
            return;
        }
        let _ = self.grant_workspace_lease(
            &self.governed_memory.visual_embeddings_workspace_lease,
            LeasePurpose::RequestVisualEmbeddings,
            total_visual_embedding_bytes,
            false,
        );
    }

    fn grant_workspace_lease(
        &self,
        lease_slot: &std::cell::Cell<Option<LeaseId>>,
        purpose: LeasePurpose,
        workspace_bytes: u64,
        always_flush_mlx_buffer_cache: bool,
    ) -> u64 {
        let kept_weight_bytes_before_lease = self.reclaimable_retained_payload_bytes();
        let capacity = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return 0;
            };
            if let Some(earlier_lease) = lease_slot.take() {
                let _ = memory_governor.give_back_lease(earlier_lease);
            }
            let (workspace_lease, capacity) = memory_governor.grant_lease(purpose, workspace_bytes);
            lease_slot.set(Some(workspace_lease));
            capacity
        };
        self.apply_kept_weight_capacity(capacity);
        let released_bytes = kept_weight_bytes_before_lease
            .saturating_sub(self.reclaimable_retained_payload_bytes());
        if always_flush_mlx_buffer_cache || released_bytes > 0 {
            let _ = self
                .runtime()
                .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
        }
        released_bytes
    }

    fn release_workspace_lease(&self, lease_slot: &std::cell::Cell<Option<LeaseId>>) {
        let capacity = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return;
            };
            if let Some(workspace_lease) = lease_slot.take() {
                let _ = memory_governor.give_back_lease(workspace_lease);
            }
            memory_governor.kept_weight_capacity()
        };
        self.apply_kept_weight_capacity(capacity);
    }

    pub(in crate::model) fn give_back_restore_workspace_lease(
        &self,
        memory_governor: &mut MemoryGovernor,
    ) {
        if let Some(restore_lease) = self.governed_memory.restore_workspace_lease.take() {
            let _ = memory_governor.give_back_lease(restore_lease);
        }
    }

    pub(in crate::model) fn give_back_sparse_kv_offload_workspace_lease(
        &self,
        memory_governor: &mut MemoryGovernor,
    ) {
        if let Some(offload_lease) = self
            .governed_memory
            .sparse_kv_offload_workspace_lease
            .take()
        {
            let _ = memory_governor.give_back_lease(offload_lease);
        }
    }

    pub(in crate::model) fn give_back_layer_major_prefill_workspace_lease(
        &self,
        memory_governor: &mut MemoryGovernor,
    ) {
        if let Some(workspace_lease) = self
            .governed_memory
            .layer_major_prefill_workspace_lease
            .take()
        {
            let _ = memory_governor.give_back_lease(workspace_lease);
        }
    }

    pub(in crate::model) fn give_back_visual_embeddings_workspace_lease(
        &self,
        memory_governor: &mut MemoryGovernor,
    ) {
        if let Some(visual_lease) = self
            .governed_memory
            .visual_embeddings_workspace_lease
            .take()
        {
            let _ = memory_governor.give_back_lease(visual_lease);
        }
    }

    /// Records the `astro_decoder_state_cache` payload bytes currently held in
    /// idle retained turn sessions so every active-request governor boundary
    /// includes them instead of reporting phantom `unaccounted_bytes` (#3604).
    pub fn set_retained_idle_context_bytes(&self, retained_idle_context_bytes: u64) {
        self.governed_memory
            .retained_idle_context_bytes
            .set(retained_idle_context_bytes);
    }

    /// Resident `astro_decoder_state_cache` bytes held in idle pooled turn sessions.
    #[must_use]
    pub fn retained_idle_context_bytes(&self) -> u64 {
        self.governed_memory.retained_idle_context_bytes.get()
    }

    #[must_use]
    pub(in crate::model) fn total_governed_context_bytes(&self, active_context_bytes: u64) -> u64 {
        active_context_bytes.saturating_add(self.retained_idle_context_bytes())
    }

    /// Leases one prompt step's `mlx_working_buffers` as `mlx_buffer_cache`
    /// headroom while a streamed complete-layer prompt with giant layers
    /// (`>= 1 GB/layer`, e.g. 512-expert Flash-Next) runs async read-ahead.
    ///
    /// Models that fit whole in memory (`stream_slot_bytes == 0`), smaller-layer
    /// models, or tight limits where the lease would displace more than 1/8 of
    /// `astro_expert_cache` lease nothing or clamp to 1/8 so warm decode tables
    /// stay intact.
    pub(in crate::model) fn lease_prompt_read_ahead_mlx_buffer_cache_headroom(
        &self,
        memory_governor: &mut MemoryGovernor,
        initial_capacity: memory_policy::ledger::KeptWeightCapacity,
        largest_complete_expert_layer_bytes: u64,
    ) -> memory_policy::ledger::KeptWeightCapacity {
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
        self.governed_memory
            .prompt_mlx_buffer_cache_headroom_lease
            .set(Some(headroom_lease));
        updated_capacity
    }

    /// Gives back any active streamed-prompt `mlx_buffer_cache` headroom lease.
    pub(in crate::model) fn give_back_prompt_mlx_buffer_cache_headroom_lease(
        &self,
        memory_governor: &mut MemoryGovernor,
    ) {
        if let Some(headroom_lease) = self
            .governed_memory
            .prompt_mlx_buffer_cache_headroom_lease
            .take()
        {
            let _ = memory_governor.give_back_lease(headroom_lease);
        }
    }

    /// The request's stored state is about to reach `context_bytes`, by
    /// tokens fed back into it between measured steps. The context account
    /// grows to that before the tokens run, so the kept weights have made
    /// room first.
    pub fn govern_context_extent(&self, active_context_bytes: u64) {
        let total_context_bytes = self.total_governed_context_bytes(active_context_bytes);
        let capacity = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return;
            };
            let context_growth_bytes =
                total_context_bytes.saturating_sub(memory_governor.accounts().context_bytes);
            if context_growth_bytes == 0 {
                return;
            }
            memory_governor.grow_context(context_growth_bytes)
        };
        self.apply_kept_weight_capacity(capacity);
    }

    /// Reconciles the ledger's `context_bytes` account after
    /// `astro_decoder_state_cache` shrinks (for example after offloading cold
    /// sparse KV blocks to SSD) so `astro_expert_cache` receives the reclaimed
    /// capacity immediately.
    pub fn govern_settle_context_bytes(&self, context_bytes: u64) {
        let capacity = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return;
            };
            memory_governor.settle_context(context_bytes)
        };
        self.apply_kept_weight_capacity(capacity);
    }

    /// Snapshot of `(limit_bytes, reply_phase_accounts, streamable_weight_bytes)`
    /// for sizing sparse `astro_decoder_state_cache` offload budgets.
    #[must_use]
    pub fn sparse_kv_offload_ledger_snapshot(
        &self,
    ) -> Option<(u64, memory_policy::ledger::LedgerAccounts, u64)> {
        let memory_governor = self.governed_memory.governor.borrow();
        let memory_governor = memory_governor.as_ref()?;
        let reply_accounts = memory_governor.accounts_while(
            memory_policy::ledger::LedgerPhase::WritingReply,
            self.retained_idle_context_bytes(),
        );
        let limit_bytes = self.memory_facts().mlx_active_memory_ceiling_bytes();
        let streamable_weight_bytes = self
            .memory_facts()
            .model_geometry()
            .complete_expert_payload_bytes;
        Some((limit_bytes, reply_accounts, streamable_weight_bytes))
    }
}
