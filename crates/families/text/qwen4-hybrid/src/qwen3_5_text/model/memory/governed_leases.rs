//! Room the memory governor leases for unusual needs, and stored state that
//! grows outside a measured step (issue #2221). Pure policy math and slot
//! helpers live in `astro_expert_cache::governance`.

use ::astro_expert_cache::governance::GovernedMemory;
pub(in crate::qwen3_5_text::model) use ::astro_expert_cache::governance::layer_major_group_workspace_budget_bytes;
use memory_policy::ledger::{LeaseId, LeasePurpose, MemoryGovernor};
use text_generation::model::memory_breakdown::TextModelMemoryOwnership;

use crate::qwen3_5_text::model::Qwen3_5Model;

impl Qwen3_5Model {
    /// Publishing `astro_ssd_prompt_cache` blocks needs `workspace_bytes` more
    /// than is free. Leases them until the next forward completes, has the
    /// `astro_expert_cache` give back that much, and returns the allocator's
    /// freed buffers to the system so the retry finds the room.
    pub fn govern_publication_workspace(
        &self,
        workspace_bytes: u64,
    ) -> Result<(), crate::qwen3_5_text::InferenceEngineError> {
        let capacity = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return Ok(());
            };
            GovernedMemory::give_back_lease_slot(
                &self.governed_memory.publication_workspace_lease,
                memory_governor,
            );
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
    pub(in crate::qwen3_5_text::model) fn give_back_publication_workspace_after_forward(&self) {
        let capacity = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return;
            };
            GovernedMemory::give_back_lease_slot(
                &self.governed_memory.publication_workspace_lease,
                memory_governor,
            );
            memory_governor.kept_weight_capacity()
        };
        self.apply_kept_weight_capacity(capacity);
    }

    /// Gives a publication lease back once the work it covered is over.
    pub(in crate::qwen3_5_text::model) fn give_back_publication_workspace(
        &self,
        memory_governor: &mut MemoryGovernor,
    ) {
        GovernedMemory::give_back_lease_slot(
            &self.governed_memory.publication_workspace_lease,
            memory_governor,
        );
    }

    /// Leases room for blocks read back from `astro_ssd_prompt_cache` until
    /// the restore is over, returning the kept weight bytes given back.
    pub fn govern_restore_workspace(&self, workspace_bytes: u64) -> u64 {
        self.grant_workspace_lease(
            &self.governed_memory.restore_workspace_lease,
            LeasePurpose::AstroSsdPromptCacheRestore,
            workspace_bytes,
            false,
        )
    }

    /// Returns the restore workspace lease.
    pub fn govern_restore_workspace_end(&self) {
        self.release_workspace_lease(&self.governed_memory.restore_workspace_lease);
    }

    /// Leases room for bounded sparse KV offload pool slabs while full-history
    /// slabs are drained to SSD and always flushes `mlx_buffer_cache` first.
    pub fn govern_sparse_kv_offload_workspace(&self, pool_allocation_bytes: u64) -> u64 {
        self.grant_workspace_lease(
            &self.governed_memory.sparse_kv_offload_workspace_lease,
            LeasePurpose::SparseKvOffload,
            pool_allocation_bytes,
            true,
        )
    }

    /// Releases the sparse KV offload workspace lease on success or failure.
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
    /// boundary-checkpoint room for an in-flight layer-major prefill group.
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

    /// Releases the layer-major prefill group workspace lease.
    pub fn govern_layer_major_prefill_workspace_end(&self) {
        self.release_workspace_lease(&self.governed_memory.layer_major_prefill_workspace_lease);
    }

    /// Synchronizes the governed lease for live visual embeddings held across
    /// active requests during prefill.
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
        let kept_weight_bytes_before_lease = self.held_expert_payload_bytes();
        let capacity = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return 0;
            };
            GovernedMemory::give_back_lease_slot(lease_slot, memory_governor);
            let (workspace_lease, capacity) = memory_governor.grant_lease(purpose, workspace_bytes);
            lease_slot.set(Some(workspace_lease));
            capacity
        };
        self.apply_kept_weight_capacity(capacity);
        let released_bytes =
            kept_weight_bytes_before_lease.saturating_sub(self.held_expert_payload_bytes());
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
            GovernedMemory::give_back_lease_slot(lease_slot, memory_governor);
            memory_governor.kept_weight_capacity()
        };
        self.apply_kept_weight_capacity(capacity);
    }

    /// Records the `astro_decoder_state_cache` payload bytes currently held in
    /// idle retained turn sessions.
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
    pub(in crate::qwen3_5_text::model) fn total_governed_context_bytes(
        &self,
        active_context_bytes: u64,
    ) -> u64 {
        self.governed_memory
            .total_governed_context_bytes(active_context_bytes)
    }

    /// Leases one prompt step's `mlx_working_buffers` as `mlx_buffer_cache`
    /// headroom while a streamed complete-layer prompt with giant layers
    /// runs async read-ahead.
    pub(in crate::qwen3_5_text::model) fn lease_prompt_read_ahead_mlx_buffer_cache_headroom(
        &self,
        memory_governor: &mut MemoryGovernor,
        initial_capacity: memory_policy::ledger::KeptWeightCapacity,
        largest_complete_expert_layer_bytes: u64,
    ) -> memory_policy::ledger::KeptWeightCapacity {
        self.governed_memory
            .lease_prompt_read_ahead_mlx_buffer_cache_headroom(
                memory_governor,
                initial_capacity,
                largest_complete_expert_layer_bytes,
            )
    }

    /// Gives back any active streamed-prompt `mlx_buffer_cache` headroom lease.
    pub(in crate::qwen3_5_text::model) fn give_back_prompt_mlx_buffer_cache_headroom_lease(
        &self,
        memory_governor: &mut MemoryGovernor,
    ) {
        GovernedMemory::give_back_lease_slot(
            &self.governed_memory.prompt_mlx_buffer_cache_headroom_lease,
            memory_governor,
        );
    }

    /// Grows the context account ahead of tokens fed back between measured steps.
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
    /// `astro_decoder_state_cache` shrinks.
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
