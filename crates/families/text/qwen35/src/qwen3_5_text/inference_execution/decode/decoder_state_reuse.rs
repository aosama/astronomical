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
        let Some(mut retained_session) = self.core.retained_live_turn_session.take() else {
            return Ok(LivePrefixAdoption::NotAdopted(Some(
                WorkerInMemoryPrefixAdoptionOutcome::NoRetainedState,
            )));
        };
        let block_token_count = restore_request
            .astro_ssd_prompt_cache
            .model_contract
            .block_token_count();
        let (checkpoint_kind, checkpoint_index) = match select_valid_adoption_checkpoint(
            &retained_session,
            restore_request,
            disk_restored_token_count,
            block_token_count,
        ) {
            Ok(selection) => selection,
            Err(not_adopted_outcome) => {
                // Drop the retained session BEFORE settling the governor so its
                // buffers return to `mlx_buffer_cache` for immediate reuse by
                // prefill rather than flushing `mlx_buffer_cache` cold.
                drop(retained_session);
                self.settle_dropped_retained_session_context();
                return Ok(LivePrefixAdoption::NotAdopted(Some(not_adopted_outcome)));
            }
        };
        let rewind_succeeded = retained_session
            .decoder_state
            .restore_turn_checkpoint(&retained_session.checkpoints[checkpoint_index].1)
            .unwrap_or(false);
        if !rewind_succeeded {
            drop(retained_session);
            self.settle_dropped_retained_session_context();
            return Ok(LivePrefixAdoption::NotAdopted(Some(
                WorkerInMemoryPrefixAdoptionOutcome::ChainMismatch,
            )));
        }
        let adopted_tokens = retained_session.checkpoints[checkpoint_index].1.token_count;
        *request_decoder_state = retained_session.decoder_state;
        if let Some(model) = self.core.model.as_ref() {
            model.govern_settle_context_bytes(request_decoder_state.payload_byte_count());
        }
        let counters = &mut self.core.astro_ssd_prompt_cache_counters;
        counters.record_astro_ssd_prompt_cache_hit(adopted_tokens);
        if !adopted_tokens.is_multiple_of(block_token_count) {
            counters.record_partial_tail_hit();
        }
        tracing::info!(
            request_id = restore_request.request_id.value(),
            checkpoint_kind = ?checkpoint_kind,
            adopted_tokens,
            complete_blocks = adopted_tokens / block_token_count,
            partial_tail_tokens = adopted_tokens % block_token_count,
            "adopted retained live turn session in place"
        );
        Ok(LivePrefixAdoption::Adopted(Box::new(
            build_adopted_restore_outcome(
                &retained_session.durable_complete_block_keys,
                restore_request.prompt_token_ids.len(),
                adopted_tokens,
                block_token_count,
            ),
        )))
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
    fn release_retained_live_turn_session(&mut self) {
        if self.core.retained_live_turn_session.take().is_some() {
            self.reclaim_after_dropping_retained_session();
        }
    }

    fn settle_dropped_retained_session_context(&self) {
        if let Some(model) = self.core.model.as_ref() {
            model.govern_settle_context_bytes(0);
        }
    }

    fn reclaim_after_dropping_retained_session(&self) {
        if let Some(model) = self.core.model.as_ref() {
            let _ = model
                .runtime()
                .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
            model.govern_settle_context_bytes(0);
        }
    }
}

fn select_valid_adoption_checkpoint(
    retained_session: &RetainedLiveTurnSession,
    restore_request: &AstroSsdPromptCacheRestoreRequest<'_>,
    disk_restored_token_count: usize,
    block_token_count: usize,
) -> Result<
    (
        text_generation::decoder_state::LiveTurnCheckpointKind,
        usize,
    ),
    WorkerInMemoryPrefixAdoptionOutcome,
> {
    let Some((checkpoint_kind, checkpoint_index)) = retained_session.select_best_checkpoint(
        restore_request.prompt_token_ids,
        restore_request.block_causal_inputs,
        block_token_count,
    ) else {
        return Err(WorkerInMemoryPrefixAdoptionOutcome::ChainMismatch);
    };
    let adopted_tokens = retained_session.checkpoints[checkpoint_index].1.token_count;
    if disk_restored_token_count > adopted_tokens {
        return Err(WorkerInMemoryPrefixAdoptionOutcome::RetainedStateShorter);
    }
    let complete_blocks = adopted_tokens / block_token_count;
    if !retained_complete_parent_is_durable(retained_session, restore_request, complete_blocks) {
        return Err(WorkerInMemoryPrefixAdoptionOutcome::ChainMismatch);
    }
    Ok((checkpoint_kind, checkpoint_index))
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
