//! Pure-ANE DFlash2 + zero-drafter `ContextCopyProposer` speculative decoding
//! runtime for `bonsai-ane` (issues #3506, #3551, #3765).
//!
//! Coordinates lazy loading of `drafter.mlmodelc` + host Q8 `selector_codebooks.bin`,
//! zero-drafter verbatim suffix/code copy rounds via `ContextCopyProposer`,
//! sliding-window prompt-tail tap buffering, zero-cost in-memory drafter KV
//! prefix rewind across multi-turn chats and `astro_ssd_prompt_cache` restores,
//! linear-chain candidate selection via `engine-core`, `verify_<W>` execution on
//! `StatefulDecoderStack`, lossless `keyed_sample` verification, parallel NEON
//! DeltaNet state commit, and Observatory drafting telemetry — all with `0.0 GB`
//! GPU memory.

use std::collections::VecDeque;
use std::time::Instant;

use ipc_protocol::{DraftingSkipReason, RequestDraftingStatistics};
use model_discovery::families::bonsai_ane::BonsaiAneDrafterManifest;
use neural_engine::decoder_run::dflash_drafter_runner::DrafterRunnerError;
use neural_engine::decoder_run::dflash_selector_codebooks::SelectorCodebookFileError;
use neural_engine::decoder_run::locked_surface_sampling::SamplingParameters;
use neural_engine::decoder_run::packed_ternary_lexicon::PackedTernaryLexicon;
use neural_engine::decoder_run::run_error::DecoderRunError;
use neural_engine::decoder_run::stateful_decoder_stack::StatefulDecoderStack;
use text_generation::speculative::context_copy_proposer::ContextCopyProposer;
use thiserror::Error;

use crate::dflash_chain_verification::{
    build_padded_verify_block, select_linear_draft_tokens, verify_linear_chain,
};
pub use crate::dflash_drafter_state::{BonsaiAneDrafterState, drafter_shape_from_manifest};
use crate::dflash_payoff::AneSpeculationPayoff;
use crate::dflash_tap_buffer::PendingTapBuffer;
use crate::loader::LoadedBonsaiAneModel;
use crate::policy::{BonsaiAneExecutionPolicy, resolve_bonsai_ane_execution_policy};

#[derive(Debug, Error)]
pub enum AneSpeculationError {
    #[error("drafter runner failed: {0}")]
    Drafter(#[from] DrafterRunnerError),
    #[error("selector codebooks failed: {0}")]
    Codebooks(#[from] SelectorCodebookFileError),
    #[error("invalid selector codebook shape in selector_codebooks.bin")]
    InvalidCodebookParts,
    #[error("decoder stack failed during speculative step: {0}")]
    DecoderRun(#[from] DecoderRunError),
}

/// Opens a request's DFlash2 + `ContextCopyProposer` speculation session,
/// resolving [`BonsaiAneExecutionPolicy`] from `drafter_manifest.hidden_channels`
/// and rewinding resident drafter KV when `astro_ssd_prompt_cache` restored a
/// shared conversation prefix.
#[must_use]
pub(crate) fn open_request_speculation_session(
    loaded: &mut LoadedBonsaiAneModel,
    keyed_seed: u64,
    full_prompt_tokens: &[u32],
    restored_prefix_len: usize,
) -> Option<AneSpeculationSession> {
    let drafter_manifest = loaded.manifest.drafter.as_ref()?;
    let policy = resolve_bonsai_ane_execution_policy(drafter_manifest.hidden_channels);
    let clamped_restored = restored_prefix_len.min(full_prompt_tokens.len());
    let restored_prefix_tokens = &full_prompt_tokens[..clamped_restored];
    let drafter_already_aligned = loaded
        .drafter
        .as_mut()
        .is_some_and(|drafter| drafter.rewind_to_restored_prefix(restored_prefix_tokens));
    Some(AneSpeculationSession::new_with_policy(
        keyed_seed,
        drafter_manifest,
        drafter_already_aligned,
        policy,
        full_prompt_tokens,
    ))
}

/// Withdraws unemitted queued tokens, flushes emitted trailing taps into
/// `loaded.drafter`, and returns the request's drafting statistics (including
/// why drafting skipped or paused when applicable).
pub(crate) fn finalize_request_speculation(
    speculation: &mut Option<AneSpeculationSession>,
    loaded: Option<&mut LoadedBonsaiAneModel>,
) -> Option<RequestDraftingStatistics> {
    let session = speculation.as_mut()?;
    session.discard_queued_tokens();
    let has_drafter = loaded.as_ref().is_some_and(|model| model.drafter.is_some());
    if let Some(drafter) = loaded.and_then(|model| model.drafter.as_mut()) {
        session.flush_emitted_taps_into_drafter(drafter);
    }
    Some(session.finalized_statistics(has_drafter))
}

/// Per-request speculative decoding state: buffered prompt/round taps, queued
/// verified tokens waiting for per-tick emission, zero-drafter suffix copier,
/// payoff guard, and telemetry.
pub(crate) struct AneSpeculationSession {
    keyed_seed: u64,
    sliding_window: usize,
    minimum_context_copy_match_tokens: usize,
    tap_buffer: PendingTapBuffer,
    drafter_initialized: bool,
    queued_tokens: VecDeque<u32>,
    payoff: AneSpeculationPayoff,
    context_copy: Option<ContextCopyProposer>,
    has_indexed_first_reply_token: bool,
    statistics: RequestDraftingStatistics,
}

impl AneSpeculationSession {
    #[cfg(test)]
    #[must_use]
    pub(crate) fn new_with_alignment(
        keyed_seed: u64,
        manifest: &BonsaiAneDrafterManifest,
        drafter_already_aligned: bool,
    ) -> Self {
        let policy = resolve_bonsai_ane_execution_policy(manifest.hidden_channels);
        Self::new_with_policy(keyed_seed, manifest, drafter_already_aligned, policy, &[])
    }

    #[must_use]
    pub(crate) fn new_with_policy(
        keyed_seed: u64,
        manifest: &BonsaiAneDrafterManifest,
        drafter_already_aligned: bool,
        policy: BonsaiAneExecutionPolicy,
        full_prompt_tokens: &[u32],
    ) -> Self {
        let tap_count = manifest.target_layer_ids.len();
        let wide_copy_enabled = manifest.block_size > 8;
        let context_copy = policy.enable_zero_drafter_context_copy.then(|| {
            ContextCopyProposer::from_prompt(full_prompt_tokens, wide_copy_enabled, None, None)
        });
        Self {
            keyed_seed,
            sliding_window: manifest.sliding_window,
            minimum_context_copy_match_tokens: policy.minimum_context_copy_match_tokens,
            tap_buffer: PendingTapBuffer::new(
                manifest.hidden_channels,
                manifest.sliding_window,
                tap_count,
            ),
            drafter_initialized: drafter_already_aligned,
            queued_tokens: VecDeque::new(),
            payoff: AneSpeculationPayoff::with_initial_break_even(
                policy.initial_break_even_kept_per_round,
            ),
            context_copy,
            has_indexed_first_reply_token: false,
            statistics: RequestDraftingStatistics::NONE,
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn statistics(&self) -> RequestDraftingStatistics {
        self.statistics
    }

    #[must_use]
    pub(crate) fn finalized_statistics(&self, has_drafter: bool) -> RequestDraftingStatistics {
        let mut statistics = self.statistics;
        if statistics.round_count == 0 {
            statistics.skip_reason = Some(if !has_drafter {
                DraftingSkipReason::DrafterUnavailable
            } else if self.payoff.is_cooling_down() {
                DraftingSkipReason::PayoffStop
            } else if !self.drafter_initialized && self.tap_buffer.pending_token_count() == 0 {
                DraftingSkipReason::NoPromptTaps
            } else {
                DraftingSkipReason::ReplyTooShort
            });
        } else if self.payoff.is_cooling_down() {
            statistics.skip_reason = Some(DraftingSkipReason::PayoffStop);
        }
        statistics
    }

    /// Appends newly committed decoder tokens to `context_copy` in exact
    /// lockstep with `StatefulDecoderStack` state commits.
    pub(crate) fn record_committed_context_tokens(&mut self, committed_token_ids: &[u32]) {
        if committed_token_ids.is_empty() {
            return;
        }
        self.has_indexed_first_reply_token = true;
        if let Some(proposer) = self.context_copy.as_mut() {
            proposer.extend_committed(committed_token_ids);
        }
    }

    /// Withdraws unemitted queued speculative tokens and trims trailing tap columns.
    pub(crate) fn discard_queued_tokens(&mut self) {
        let unused_queued = self.queued_tokens.len();
        self.queued_tokens.clear();
        if unused_queued > 0 {
            self.tap_buffer
                .discard_trailing_tokens(unused_queued.saturating_sub(1));
            let unused_u32 = u32::try_from(unused_queued).unwrap_or(u32::MAX);
            self.statistics.withdraw_unsent_accepted_tokens(unused_u32);
        }
    }

    /// Flushes remaining emitted taps into `drafter` when its runner is resident.
    pub(crate) fn flush_emitted_taps_into_drafter(&mut self, drafter: &mut BonsaiAneDrafterState) {
        if !drafter.is_runner_loaded() || self.tap_buffer.pending_token_count() == 0 {
            return;
        }
        if let Err(flush_error) = self.ingest_all_pending_taps(drafter) {
            tracing::debug!(%flush_error, "skipping end-of-turn DFlash2 tap flush");
        }
    }

    #[must_use]
    pub(crate) fn pop_queued_token(&mut self) -> Option<u32> {
        self.queued_tokens.pop_front()
    }

    /// Records target taps for `[step_first_position .. step_first_position + step_tokens.len())`
    /// produced by a prompt prefill or fallback `reply_1` step.
    pub(crate) fn record_step_taps(
        &mut self,
        stack: &StatefulDecoderStack,
        step_first_position: usize,
        step_tokens: &[u32],
        full_prompt_tokens: Option<&[u32]>,
    ) -> Result<(), DecoderRunError> {
        let step_width = step_tokens.len();
        if self.tap_buffer.tap_count() == 0 || step_width == 0 {
            return Ok(());
        }
        let total_prompt_len = full_prompt_tokens.map_or(0, <[u32]>::len);
        let prompt_tail_start = total_prompt_len.saturating_sub(self.sliding_window);
        if total_prompt_len > 0 && step_first_position + step_width <= prompt_tail_start {
            return Ok(());
        }
        let mut step_taps = Vec::new();
        stack.read_last_step_draft_taps(step_width, &mut step_taps)?;
        self.tap_buffer.append_channel_major_taps(
            &step_taps,
            step_tokens,
            step_first_position,
            full_prompt_tokens,
        );
        Ok(())
    }

    /// Returns `true` when this session can execute a speculative round right now.
    #[must_use]
    pub(crate) fn can_speculate(
        &self,
        stack: &StatefulDecoderStack,
        block_size: usize,
        remaining_token_budget: u16,
    ) -> bool {
        if self.payoff.is_cooling_down() || remaining_token_budget < 2 {
            return false;
        }
        if !self.drafter_initialized && self.tap_buffer.pending_token_count() == 0 {
            return false;
        }
        stack.can_verify_block(block_size)
    }

    /// Records a committed plain `reply_1` fallback token into `context_copy`
    /// and updates the payoff timer, returning `true` when tap capture is
    /// required to keep drafter KV continuity unbroken.
    pub(crate) fn note_fallback_committed_token(
        &mut self,
        committed_token_id: u32,
        plain_elapsed_ms: f64,
        speculation_is_resident: bool,
    ) -> bool {
        self.record_committed_context_tokens(&[committed_token_id]);
        self.payoff.record_plain_token(plain_elapsed_ms);
        !speculation_is_resident || self.payoff.should_record_plain_step_taps()
    }

    /// Queries `ContextCopyProposer` for a high-confidence zero-drafter suffix
    /// continuation (`1..=proposal_slots` tokens) before touching `drafter.mlmodelc`.
    pub(crate) fn try_propose_zero_drafter_copy(
        &mut self,
        proposal_slots: usize,
    ) -> Option<Vec<u32>> {
        if self.payoff.is_cooling_down() || proposal_slots == 0 {
            return None;
        }
        let proposer = self.context_copy.as_mut()?;
        let copied_chain = proposer.propose_for_dflash_skip(proposal_slots);
        let match_length = proposer.take_last_standalone_match_length().unwrap_or(0);
        if copied_chain.is_empty() || match_length < self.minimum_context_copy_match_tokens {
            return None;
        }
        Some(copied_chain)
    }

    /// Runs one complete pure-ANE speculative round starting from
    /// `anchor_token_id` (not yet in target state), taking the zero-drafter
    /// `ContextCopyProposer` fast path when a suffix match is available and
    /// falling back to neural `DFlash2` otherwise.
    pub(crate) fn run_speculative_round(
        &mut self,
        drafter: &mut BonsaiAneDrafterState,
        stack: &mut StatefulDecoderStack,
        lexicon: &PackedTernaryLexicon,
        anchor_token_id: u32,
        sampling: SamplingParameters,
    ) -> Result<u32, AneSpeculationError> {
        let block_size = drafter.manifest.block_size;
        let proposal_slots = block_size - 1;
        self.record_committed_context_tokens(&[anchor_token_id]);

        if let Some(copied_chain) = self.try_propose_zero_drafter_copy(proposal_slots) {
            return self.run_zero_drafter_copy_round(
                stack,
                lexicon,
                anchor_token_id,
                &copied_chain,
                block_size,
                sampling,
            );
        }

        self.run_neural_dflash_round(drafter, stack, lexicon, anchor_token_id, sampling)
    }

    fn run_zero_drafter_copy_round(
        &mut self,
        stack: &mut StatefulDecoderStack,
        lexicon: &PackedTernaryLexicon,
        anchor_token_id: u32,
        copied_chain: &[u32],
        block_size: usize,
        sampling: SamplingParameters,
    ) -> Result<u32, AneSpeculationError> {
        let verify_was_cold =
            !stack.is_verify_block_resident(block_size) || !stack.are_speculative_heads_loaded();
        let round_started = Instant::now();
        let anchor_position = stack.position() as u64;
        let verify_tokens = build_padded_verify_block(anchor_token_id, copied_chain, block_size);
        let distributions =
            stack.step_verify_block_distributions_only(&verify_tokens, lexicon, sampling)?;
        let (emitted_chain, accepted_draft_count) = verify_linear_chain(
            copied_chain,
            &distributions,
            anchor_position,
            sampling,
            self.keyed_seed,
        );
        let committed_count = accepted_draft_count + 1;
        let mut verified_taps = Vec::new();
        stack.commit_verified_prefix_and_read_taps(committed_count, &mut verified_taps)?;
        let round_elapsed_ms = if verify_was_cold {
            0.0
        } else {
            round_started.elapsed().as_secs_f64() * 1_000.0
        };
        Ok(self.finish_zero_drafter_copy_round(
            &verify_tokens[..committed_count],
            &verified_taps,
            anchor_position as usize,
            copied_chain.len(),
            accepted_draft_count,
            emitted_chain,
            round_elapsed_ms,
        ))
    }

    /// Commits a verified zero-drafter copy round into `PendingTapBuffer`
    /// (preserving un-ingested prompt/previous taps!), `ContextCopyProposer`,
    /// and drafting telemetry, then queues remaining emitted tokens.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_zero_drafter_copy_round(
        &mut self,
        committed_verify_tokens: &[u32],
        verified_taps: &[Vec<u16>],
        anchor_position: usize,
        proposed_copy_count: usize,
        accepted_draft_count: usize,
        emitted_chain: Vec<u32>,
        round_elapsed_ms: f64,
    ) -> u32 {
        self.tap_buffer.append_channel_major_taps(
            verified_taps,
            committed_verify_tokens,
            anchor_position,
            None,
        );
        if committed_verify_tokens.len() > 1 {
            self.record_committed_context_tokens(&committed_verify_tokens[1..]);
        }
        if let Some(proposer) = self.context_copy.as_mut() {
            proposer.observe_round(accepted_draft_count, proposed_copy_count);
        }
        self.statistics
            .record_round(proposed_copy_count as u32, accepted_draft_count as u32);
        if accepted_draft_count > 0 {
            self.payoff
                .record_speculative_round(accepted_draft_count, round_elapsed_ms);
        }
        self.enqueue_and_take_first_emitted(emitted_chain)
    }

    fn run_neural_dflash_round(
        &mut self,
        drafter: &mut BonsaiAneDrafterState,
        stack: &mut StatefulDecoderStack,
        lexicon: &PackedTernaryLexicon,
        anchor_token_id: u32,
        sampling: SamplingParameters,
    ) -> Result<u32, AneSpeculationError> {
        let was_cold = drafter.runner.is_none();
        drafter.ensure_loaded()?;
        let round_started = Instant::now();
        let block_size = drafter.manifest.block_size;
        let proposal_slots = block_size - 1;
        let top_k = drafter.manifest.selector_top_k;
        let mask_token_id = drafter.manifest.mask_token_id;
        let anchor_position = stack.position() as u64;

        let (round_taps_storage, round_token_ids) = self.sync_pending_taps_into_drafter(drafter)?;
        let mut block_tokens = vec![mask_token_id; block_size];
        block_tokens[0] = anchor_token_id;
        lexicon
            .write_channel_major_meanings(&block_tokens, &mut drafter.block_embeddings_scratch)
            .map_err(DecoderRunError::from)?;

        let round_tap_refs: Vec<&[u16]> = round_taps_storage.iter().map(Vec::as_slice).collect();
        let runner = drafter.runner.as_mut().expect("drafter runner loaded");
        runner.draft_round_zero_copy_with_tokens(
            &round_tap_refs,
            &round_token_ids,
            &drafter.block_embeddings_scratch,
        )?;
        self.drafter_initialized = true;

        let runner_ref = drafter.runner.as_ref().expect("drafter runner loaded");
        let (candidate_ids, unary_scores) = stack.run_draft_output_head_from_aliased_drafter(
            runner_ref.draft_program(),
            proposal_slots,
            top_k,
        )?;
        let draft_tokens = select_linear_draft_tokens(
            drafter.codebooks.as_ref(),
            &candidate_ids,
            &unary_scores,
            runner_ref.selector_projected_f32(),
            proposal_slots,
            top_k,
            drafter.manifest.selector_rank.unwrap_or(0),
            anchor_token_id,
            anchor_position,
            sampling,
            self.keyed_seed,
        );

        let mut verify_tokens = Vec::with_capacity(block_size);
        verify_tokens.push(anchor_token_id);
        verify_tokens.extend_from_slice(&draft_tokens);
        let distributions =
            stack.step_verify_block_distributions_only(&verify_tokens, lexicon, sampling)?;
        let (emitted_chain, accepted_draft_count) = verify_linear_chain(
            &draft_tokens,
            &distributions,
            anchor_position,
            sampling,
            self.keyed_seed,
        );
        let committed_count = accepted_draft_count + 1;
        let taps_out = self.tap_buffer.reset_for_verified_taps_write(
            &verify_tokens[..committed_count],
            anchor_position as usize,
        );
        stack.commit_verified_prefix_and_read_taps(committed_count, taps_out)?;
        if committed_count > 1 {
            self.record_committed_context_tokens(&verify_tokens[1..committed_count]);
        }
        let round_elapsed_ms = if was_cold {
            0.0
        } else {
            round_started.elapsed().as_secs_f64() * 1_000.0
        };
        self.record_round_stats(proposal_slots, accepted_draft_count, round_elapsed_ms);
        Ok(self.enqueue_and_take_first_emitted(emitted_chain))
    }

    fn enqueue_and_take_first_emitted(&mut self, emitted_chain: Vec<u32>) -> u32 {
        let mut emitted_iter = emitted_chain.into_iter();
        let first_emitted = emitted_iter
            .next()
            .expect("verify always produces >= 1 token");
        self.queued_tokens.extend(emitted_iter);
        first_emitted
    }

    fn sync_pending_taps_into_drafter(
        &mut self,
        drafter: &mut BonsaiAneDrafterState,
    ) -> Result<(Vec<Vec<u16>>, Vec<u32>), AneSpeculationError> {
        let block_size = drafter.manifest.block_size;
        let pending_count = self.tap_buffer.pending_token_count();
        if pending_count == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let next_drafter_pos = drafter
            .runner
            .as_ref()
            .expect("drafter runner loaded")
            .next_context_position();
        let is_contiguous = self.drafter_initialized
            && next_drafter_pos == self.tap_buffer.first_pending_position();
        if is_contiguous && pending_count <= block_size {
            return Ok(self.tap_buffer.take_for_direct_round());
        }
        self.ingest_all_pending_taps(drafter)?;
        Ok((Vec::new(), Vec::new()))
    }

    fn ingest_all_pending_taps(
        &mut self,
        drafter: &mut BonsaiAneDrafterState,
    ) -> Result<(), AneSpeculationError> {
        let runner = drafter.runner.as_mut().expect("drafter runner loaded");
        let first_pos = self.tap_buffer.first_pending_position();
        let is_contiguous = self.drafter_initialized && runner.next_context_position() == first_pos;
        if !is_contiguous {
            if let Some(prefix_before) = self
                .tap_buffer
                .prefix_before_first_position()
                .filter(|prefix| prefix.len() == first_pos)
            {
                runner.reset_with_prefix(prefix_before)?;
            } else {
                runner.reset(first_pos)?;
            }
        }
        let tap_refs: Vec<&[u16]> = self
            .tap_buffer
            .pending_taps()
            .iter()
            .map(Vec::as_slice)
            .collect();
        runner.ingest_context_taps_with_tokens(&tap_refs, self.tap_buffer.pending_token_ids())?;
        self.drafter_initialized = true;
        self.tap_buffer.clear_after_bulk_ingest();
        Ok(())
    }

    fn record_round_stats(
        &mut self,
        drafted_count: usize,
        accepted_draft_count: usize,
        round_elapsed_ms: f64,
    ) {
        self.statistics
            .record_round(drafted_count as u32, accepted_draft_count as u32);
        self.payoff
            .record_speculative_round(accepted_draft_count, round_elapsed_ms);
    }
}

#[cfg(test)]
#[path = "dflash_speculation_tests.rs"]
pub(crate) mod tests;
