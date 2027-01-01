//! The engine's part of an `astro_ssd_prompt_cache` restore: adopting a
//! retained live turn session in place (rewinding to the deepest compatible
//! checkpoint) and leasing room from the memory governor for disk restores.
//! The rest of the restore lives in
//! `text_generation::generation_loop::astro_ssd_prompt_cache_restore`.

use ipc_protocol::{
    WorkerAstroSsdPromptCacheLookupOutcome, WorkerAstroSsdPromptCacheRequestDiagnostics,
    WorkerInMemoryPrefixAdoptionOutcome,
};
use text_generation::decoder_state::{RequestDecoderStateStack, RetainedLiveTurnSession};
use text_generation::generation_loop::astro_ssd_prompt_cache_restore::{
    AstroSsdPromptCacheRestoreOutcome, AstroSsdPromptCacheRestoreRequest, LivePrefixAdoption,
    TextAstroSsdPromptCacheRestoreHooks,
};
use text_generation::model::TextServingModel;

use crate::{AstroSsdPromptCacheBlockKey, InferenceEngineError, PerformanceAttribution};

use crate::qwen3_5_text::inference_execution::Qwen3_5EngineState;

impl TextAstroSsdPromptCacheRestoreHooks for Qwen3_5EngineState {
    fn adopt_retained_live_prefix(
        &mut self,
        restore_request: &AstroSsdPromptCacheRestoreRequest<'_>,
        disk_restored_token_count: usize,
        request_decoder_state: &mut RequestDecoderStateStack,
        _performance_attribution: &mut PerformanceAttribution,
    ) -> Result<LivePrefixAdoption, InferenceEngineError> {
        if !self
            .core
            .chunking
            .experimental_in_memory_prefix_adoption_enabled
        {
            self.release_retained_live_turn_session();
            return Ok(LivePrefixAdoption::NotAdopted(None));
        }
        let block_token_count = restore_request
            .astro_ssd_prompt_cache
            .model_contract
            .block_token_count();
        let adopted = match self.core.retained_live_turn_sessions.adopt_best_matching(
            restore_request.prompt_token_ids,
            restore_request.block_causal_inputs,
            block_token_count,
            disk_restored_token_count,
            |retained_session, complete_blocks| {
                retained_complete_parent_is_durable(
                    retained_session,
                    restore_request,
                    complete_blocks,
                )
            },
        ) {
            Ok(adopted) => adopted,
            Err((not_adopted_outcome, dropped_unmatched)) => {
                if dropped_unmatched {
                    self.reclaim_dropped_retained_session_buffers();
                }
                self.reconcile_retained_sessions_for_incoming_prompt(
                    restore_request.prompt_token_ids.len(),
                );
                return Ok(LivePrefixAdoption::NotAdopted(Some(not_adopted_outcome)));
            }
        };
        Ok(self.finish_adopted_live_prefix(
            restore_request,
            block_token_count,
            adopted,
            request_decoder_state,
        ))
    }

    /// Leases room from the memory governor for the blocks a restore loads
    /// beside the stored state they become, and returns the kept weight
    /// bytes given back for it. A restore that fails leaves the lease to
    /// the end of the request, which gives it back.
    fn lease_restore_workspace(
        &self,
        restore_workspace_bytes: usize,
    ) -> Result<u64, InferenceEngineError> {
        let model = self.core.loaded_model()?;
        Ok(model
            .govern_restore_workspace(u64::try_from(restore_workspace_bytes).unwrap_or(u64::MAX)))
    }

    /// The restored blocks have joined the stored state: their room goes
    /// back to the kept weights.
    fn give_back_restore_workspace(&self) {
        if let Some(model) = self.core.model.as_ref() {
            model.govern_restore_workspace_end();
        }
    }
}

impl Qwen3_5EngineState {
    fn finish_adopted_live_prefix(
        &mut self,
        restore_request: &AstroSsdPromptCacheRestoreRequest<'_>,
        block_token_count: usize,
        mut adopted: text_generation::decoder_state::AdoptedPooledTurnSession,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> LivePrefixAdoption {
        let rewind_succeeded = adopted
            .session
            .decoder_state
            .restore_turn_checkpoint(&adopted.session.checkpoints[adopted.checkpoint_index].1)
            .unwrap_or(false);
        if !rewind_succeeded {
            drop(adopted.session);
            self.reclaim_dropped_retained_session_buffers();
            self.reconcile_retained_sessions_for_incoming_prompt(
                restore_request.prompt_token_ids.len(),
            );
            return LivePrefixAdoption::NotAdopted(Some(
                WorkerInMemoryPrefixAdoptionOutcome::ChainMismatch,
            ));
        }
        let adopted_tokens = adopted.adopted_tokens;
        *request_decoder_state = adopted.session.decoder_state;
        let incoming_prompt_bytes =
            self.incoming_prompt_context_reservation_bytes(restore_request.prompt_token_ids.len());
        self.reconcile_retained_sessions_for_incoming_prompt(
            restore_request.prompt_token_ids.len(),
        );
        if let Some(model) = self.core.model.as_ref() {
            // Keep at least the full incoming prompt reservation so adopting a
            // short prefix of a long prompt never shrinks the ledger below what
            // the remaining prefill suffix will allocate.
            let incoming_or_adopted_bytes = request_decoder_state
                .payload_byte_count()
                .max(incoming_prompt_bytes);
            model.govern_settle_context_bytes(
                self.core
                    .total_context_payload_bytes()
                    .saturating_add(incoming_or_adopted_bytes),
            );
        }
        let counters = &mut self.core.astro_ssd_prompt_cache_counters;
        counters.record_astro_ssd_prompt_cache_hit(adopted_tokens);
        if !adopted_tokens.is_multiple_of(block_token_count) {
            counters.record_partial_tail_hit();
        }
        tracing::info!(
            request_id = restore_request.request_id.value(),
            checkpoint_kind = ?adopted.checkpoint_kind,
            adopted_tokens,
            was_slot_zero = adopted.was_slot_zero,
            complete_blocks = adopted_tokens / block_token_count,
            partial_tail_tokens = adopted_tokens % block_token_count,
            "adopted retained live turn session in place"
        );
        LivePrefixAdoption::Adopted(Box::new(build_adopted_restore_outcome(
            &adopted.session.durable_complete_block_keys,
            restore_request.prompt_token_ids.len(),
            adopted_tokens,
            block_token_count,
        )))
    }

    fn release_retained_live_turn_session(&mut self) {
        if self.core.retained_live_turn_sessions.clear() {
            self.reclaim_dropped_retained_session_buffers();
        }
        if let Some(model) = self.core.model.as_ref() {
            model.set_retained_idle_context_bytes(0);
        }
    }

    /// Evicts any idle retained turn sessions that cannot safely coexist with
    /// an incoming prompt of `incoming_prompt_token_count` tokens, flushes freed
    /// Metal buffers before `astro_ssd_prompt_cache` restore allocates, and
    /// syncs surviving idle bytes into `MemoryGovernor` (#3604).
    pub(in crate::qwen3_5_text::inference_execution) fn reconcile_retained_sessions_for_incoming_prompt(
        &mut self,
        incoming_prompt_token_count: usize,
    ) {
        let Some(maximum_retained_bytes) = self
            .core
            .model
            .as_ref()
            .map(|model| model.maximum_retained_idle_context_bytes())
        else {
            return;
        };
        let incoming_prompt_bytes =
            self.incoming_prompt_context_reservation_bytes(incoming_prompt_token_count);
        if self
            .core
            .retained_live_turn_sessions
            .evict_to_coexist_with_incoming(incoming_prompt_bytes, maximum_retained_bytes)
        {
            self.reclaim_dropped_retained_session_buffers();
        }
        let surviving_retained_bytes = self
            .core
            .retained_live_turn_sessions
            .total_retained_payload_bytes();
        if let Some(model) = self.core.model.as_ref() {
            model.set_retained_idle_context_bytes(surviving_retained_bytes);
            // Settle to surviving idle + active + incoming prompt bytes so an
            // evicted retained session returns its room immediately without
            // dropping the active prompt's reservation (#3458).
            model.govern_settle_context_bytes(
                self.core
                    .total_context_payload_bytes()
                    .saturating_add(incoming_prompt_bytes),
            );
        }
    }

    fn incoming_prompt_context_reservation_bytes(&self, incoming_prompt_token_count: usize) -> u64 {
        u64::try_from(
            incoming_prompt_token_count
                .saturating_mul(self.core.context_memory_reservation_bytes_per_token),
        )
        .unwrap_or(u64::MAX)
    }

    /// Reclaims Metal buffers freed by dropping an unadoptable retained turn
    /// session without calling `govern_settle_context_bytes(0)`: `govern_request_start`
    /// already reserved the active request's prompt context bytes, and zeroing
    /// that reservation would prevent the governor from evicting `astro_expert_cache`
    /// during large `astro_ssd_prompt_cache` restores (#3458).
    fn reclaim_dropped_retained_session_buffers(&self) {
        if let Some(model) = self.core.model.as_ref() {
            let _ = model
                .runtime()
                .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
        }
    }
}

fn build_adopted_restore_outcome(
    durable_complete_block_keys: &[AstroSsdPromptCacheBlockKey],
    prompt_token_count: usize,
    adopted_tokens: usize,
    block_token_count: usize,
) -> AstroSsdPromptCacheRestoreOutcome {
    let complete_blocks = adopted_tokens / block_token_count;
    let partial_tail_tokens = adopted_tokens % block_token_count;
    let complete_prompt_block_count =
        u64::try_from(prompt_token_count / block_token_count).unwrap_or(u64::MAX);
    let last_restored_block_key =
        (complete_blocks > 0).then(|| durable_complete_block_keys[complete_blocks - 1].clone());
    let restored_complete_block_keys = durable_complete_block_keys[..complete_blocks].to_vec();
    let diagnostics = WorkerAstroSsdPromptCacheRequestDiagnostics {
        lookup_outcome: WorkerAstroSsdPromptCacheLookupOutcome::Hit,
        block_token_count: u64::try_from(block_token_count).unwrap_or(u64::MAX),
        complete_prompt_block_count,
        maximum_restorable_block_count: complete_prompt_block_count,
        matched_sequence_state_block_count: u64::try_from(complete_blocks).unwrap_or(u64::MAX),
        restored_block_count: u64::try_from(complete_blocks).unwrap_or(u64::MAX),
        partial_tail_block_token_count: (partial_tail_tokens != 0)
            .then(|| u64::try_from(partial_tail_tokens).unwrap_or(u64::MAX)),
        first_missing_sequence_state_block_index: None,
        miss_reason: None,
        expected_block_hash_prefix: None,
        startup_cleanup_evidence: None,
        published_block_count: 0,
        allocator_bytes_cleared_for_publication: 0,
        expert_bytes_reclaimed_for_publication: 0,
        expert_bytes_reclaimed_for_restore: 0,
        in_memory_prefix_adoption: Some(WorkerInMemoryPrefixAdoptionOutcome::Adopted),
    };
    AstroSsdPromptCacheRestoreOutcome {
        astro_ssd_prompt_cache_restored_token_count: u32::try_from(adopted_tokens)
            .unwrap_or(u32::MAX),
        restored_token_count: adopted_tokens,
        last_restored_astro_ssd_prompt_cache_block_key: last_restored_block_key,
        restored_complete_block_keys,
        astro_ssd_prompt_cache_diagnostics: diagnostics,
    }
}

fn retained_complete_parent_is_durable(
    retained_session: &RetainedLiveTurnSession,
    restore_request: &AstroSsdPromptCacheRestoreRequest<'_>,
    complete_blocks: usize,
) -> bool {
    if complete_blocks == 0 {
        return true;
    }
    let Some(parent_key) = retained_session
        .durable_complete_block_keys
        .get(complete_blocks - 1)
    else {
        return false;
    };
    restore_request
        .astro_ssd_prompt_cache
        .has_kv_block(&parent_key.block_hash())
}
