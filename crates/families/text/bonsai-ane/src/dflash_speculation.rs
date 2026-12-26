//! Pure-ANE DFlash2 speculative decoding runtime for `bonsai-ane` (issues #3506, #3551).
//!
//! Coordinates lazy loading of `drafter.mlmodelc` + host Q8 `selector_codebooks.bin`,
//! sliding-window prompt-tail tap buffering, zero-cost in-memory drafter KV
//! prefix rewind across multi-turn chats and `astro_ssd_prompt_cache` restores,
//! linear-chain candidate selection via `engine-core`, `verify_<W>` execution on
//! `StatefulDecoderStack`, lossless `keyed_sample` verification, parallel NEON
//! DeltaNet state commit, and Observatory drafting telemetry — all with `0.0 GB`
//! GPU memory.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Instant;

use engine_core::speculative_decoding::dflash_drafter::{
    DraftTreeOptions, HostLinearChainInputs, HostQ8Codebook, KeyedNoise, select_host_linear_chain,
};
use engine_core::speculative_decoding::keyed_sampling::{RequestKeyedNoise, keyed_sample};
use engine_core::speculative_decoding::verification_decision::TargetDistribution;
use ipc_protocol::{DraftingSkipReason, RequestDraftingStatistics};
use model_discovery::families::bonsai_ane::{
    BonsaiAneDrafterAttentionKind, BonsaiAneDrafterManifest,
};
use neural_engine::core_ml::CoreMlComputeUnits;
use neural_engine::decoder_run::dflash_drafter_runner::{DFlashDrafterRunner, DrafterRunnerError};
use neural_engine::decoder_run::dflash_selector_codebooks::{
    SelectorCodebookFileError, read_selector_codebooks_file,
};
use neural_engine::decoder_run::locked_surface_sampling::{
    FilteredTargetDistribution, SamplingParameters,
};
use neural_engine::decoder_run::packed_ternary_lexicon::PackedTernaryLexicon;
use neural_engine::decoder_run::run_error::DecoderRunError;
use neural_engine::decoder_run::stateful_decoder_stack::StatefulDecoderStack;
use neural_engine::documents::dflash_drafter::{DFlashDrafterShape, DrafterLayerAttentionKind};
use thiserror::Error;

use crate::dflash_payoff::AneSpeculationPayoff;
use crate::dflash_tap_buffer::PendingTapBuffer;
use crate::loader::LoadedBonsaiAneModel;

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

/// Converts a manifest's drafter entry into the `neural-engine` shape descriptor.
#[must_use]
pub fn drafter_shape_from_manifest(drafter: &BonsaiAneDrafterManifest) -> DFlashDrafterShape {
    DFlashDrafterShape {
        hidden_size: drafter.hidden_channels,
        intermediate_size: drafter.intermediate_channels,
        attention_head_count: drafter.attention_heads,
        key_value_head_count: drafter.key_value_heads,
        head_dimension: drafter.head_dimension,
        block_size: drafter.block_size,
        target_tap_count: drafter.target_layer_ids.len(),
        sliding_window: drafter.sliding_window,
        kv_slot_count: drafter.kv_slot_count,
        ingest_context_width: drafter.ingest_context_width,
        layer_attention: drafter
            .layer_attention
            .iter()
            .map(|kind| match kind {
                BonsaiAneDrafterAttentionKind::SlidingWindow => {
                    DrafterLayerAttentionKind::SlidingWindow
                }
                BonsaiAneDrafterAttentionKind::Full => DrafterLayerAttentionKind::Full,
            })
            .collect(),
        block_is_causal: drafter.block_is_causal,
        conv_kernel_size: drafter.conv_kernel_size,
        conv_group_size: drafter.conv_group_size,
        selector_rank: drafter.selector_rank,
        rms_norm_epsilon: drafter.rms_norm_epsilon,
        rope_theta: drafter.rope_theta,
    }
}

struct HostSelectorCodebooks {
    predecessor: HostQ8Codebook,
    successor: HostQ8Codebook,
}

/// Model-scoped DFlash2 drafter handle held by `LoadedBonsaiAneModel`.
///
/// Defers loading `drafter.mlmodelc` and `selector_codebooks.bin` until
/// background warmup finishes or the first speculative decode round runs.
pub struct BonsaiAneDrafterState {
    bundle_directory: PathBuf,
    manifest: BonsaiAneDrafterManifest,
    runner: Option<DFlashDrafterRunner>,
    codebooks: Option<HostSelectorCodebooks>,
    block_embeddings_scratch: Vec<u16>,
}

impl BonsaiAneDrafterState {
    #[must_use]
    pub fn open(bundle_directory: &Path, manifest: BonsaiAneDrafterManifest) -> Self {
        let block_buf_len = manifest.hidden_channels * manifest.block_size;
        Self {
            bundle_directory: bundle_directory.to_path_buf(),
            manifest,
            runner: None,
            codebooks: None,
            block_embeddings_scratch: vec![0_u16; block_buf_len],
        }
    }

    #[must_use]
    pub fn manifest(&self) -> &BonsaiAneDrafterManifest {
        &self.manifest
    }

    #[must_use]
    pub(crate) fn is_runner_loaded(&self) -> bool {
        self.runner.is_some()
    }

    #[must_use]
    pub(crate) fn runner_load_target(&self) -> (PathBuf, DFlashDrafterShape) {
        (
            self.bundle_directory.join(&self.manifest.drafter_file),
            drafter_shape_from_manifest(&self.manifest),
        )
    }

    /// Rewinds the resident drafter KV buffer to `restored_prefix_tokens` when
    /// it already holds a valid window covering `[0 .. restored_prefix_tokens.len())`.
    #[must_use]
    pub(crate) fn rewind_to_restored_prefix(&mut self, restored_prefix_tokens: &[u32]) -> bool {
        if restored_prefix_tokens.is_empty() {
            return false;
        }
        self.runner
            .as_mut()
            .is_some_and(|runner| runner.rewind_to_matching_prefix(restored_prefix_tokens))
    }

    /// Installs a pre-loaded [`DFlashDrafterRunner`] and ensures host Q8
    /// `selector_codebooks.bin` is loaded so the first decode round never
    /// blocks on Core ML specialization.
    pub(crate) fn install_loaded_runner(
        &mut self,
        runner: DFlashDrafterRunner,
    ) -> Result<(), AneSpeculationError> {
        self.runner = Some(runner);
        self.ensure_codebooks_loaded()
    }

    /// Ensures `drafter.mlmodelc` and optional `selector_codebooks.bin` are resident.
    pub fn ensure_loaded(&mut self) -> Result<(), AneSpeculationError> {
        if self.runner.is_none() {
            let (model_path, shape) = self.runner_load_target();
            let runner = DFlashDrafterRunner::load(
                &model_path,
                shape,
                CoreMlComputeUnits::CpuAndNeuralEngine,
            )?;
            self.runner = Some(runner);
        }
        self.ensure_codebooks_loaded()
    }

    fn ensure_codebooks_loaded(&mut self) -> Result<(), AneSpeculationError> {
        if self.codebooks.is_none()
            && let Some(codebooks_file) = &self.manifest.selector_codebooks_file
        {
            let loaded = read_selector_codebooks_file(&self.bundle_directory.join(codebooks_file))?;
            let predecessor = HostQ8Codebook::from_parts(
                loaded.predecessor_words,
                loaded.predecessor_scales_f32,
                loaded.predecessor_biases_f32,
                loaded.vocabulary_size,
                loaded.rank,
            )
            .ok_or(AneSpeculationError::InvalidCodebookParts)?;
            let successor = HostQ8Codebook::from_parts(
                loaded.successor_words,
                loaded.successor_scales_f32,
                loaded.successor_biases_f32,
                loaded.vocabulary_size,
                loaded.rank,
            )
            .ok_or(AneSpeculationError::InvalidCodebookParts)?;
            self.codebooks = Some(HostSelectorCodebooks {
                predecessor,
                successor,
            });
        }
        Ok(())
    }
}

/// Opens a request's DFlash2 speculation session, rewinding resident drafter KV
/// when `astro_ssd_prompt_cache` restored a shared conversation prefix.
#[must_use]
pub(crate) fn open_request_speculation_session(
    loaded: &mut LoadedBonsaiAneModel,
    keyed_seed: u64,
    restored_prefix_tokens: &[u32],
) -> Option<AneSpeculationSession> {
    let drafter_manifest = loaded.manifest.drafter.as_ref()?;
    let drafter_already_aligned = loaded
        .drafter
        .as_mut()
        .is_some_and(|drafter| drafter.rewind_to_restored_prefix(restored_prefix_tokens));
    Some(AneSpeculationSession::new_with_alignment(
        keyed_seed,
        drafter_manifest,
        drafter_already_aligned,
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
/// verified tokens waiting for per-tick emission, payoff guard, and telemetry.
pub(crate) struct AneSpeculationSession {
    keyed_seed: u64,
    sliding_window: usize,
    tap_buffer: PendingTapBuffer,
    drafter_initialized: bool,
    queued_tokens: VecDeque<u32>,
    payoff: AneSpeculationPayoff,
    statistics: RequestDraftingStatistics,
}

impl AneSpeculationSession {
    #[must_use]
    pub(crate) fn new_with_alignment(
        keyed_seed: u64,
        manifest: &BonsaiAneDrafterManifest,
        drafter_already_aligned: bool,
    ) -> Self {
        let tap_count = manifest.target_layer_ids.len();
        Self {
            keyed_seed,
            sliding_window: manifest.sliding_window,
            tap_buffer: PendingTapBuffer::new(
                manifest.hidden_channels,
                manifest.sliding_window,
                tap_count,
            ),
            drafter_initialized: drafter_already_aligned,
            queued_tokens: VecDeque::new(),
            payoff: AneSpeculationPayoff::new(),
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

    /// Notes one plain `reply_1` fallback token and its wall-clock latency,
    /// returning `true` when tap capture is needed to keep drafter context contiguous.
    pub(crate) fn note_fallback_token(&mut self, plain_elapsed_ms: f64) -> bool {
        self.payoff.record_plain_token(plain_elapsed_ms);
        self.payoff.should_record_plain_step_taps()
    }

    /// Runs one complete pure-ANE DFlash2 speculative round starting from
    /// `anchor_token_id` (not yet in target state), commits the accepted prefix
    /// to `stack`, queues the verified tokens, and returns the first token to emit.
    pub(crate) fn run_speculative_round(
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
        let round_elapsed_ms = if was_cold {
            0.0
        } else {
            round_started.elapsed().as_secs_f64() * 1_000.0
        };
        self.record_round_stats(proposal_slots, accepted_draft_count, round_elapsed_ms);

        let mut emitted_iter = emitted_chain.into_iter();
        let first_emitted = emitted_iter
            .next()
            .expect("verify always produces >= 1 token");
        self.queued_tokens.extend(emitted_iter);
        Ok(first_emitted)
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
            if let Some(prefix_before) = self.tap_buffer.prefix_before_first_position() {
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

#[allow(clippy::too_many_arguments)]
fn select_linear_draft_tokens(
    codebooks: Option<&HostSelectorCodebooks>,
    candidate_ids: &[u32],
    unary_scores: &[f32],
    selector_projected: &[f32],
    proposal_slots: usize,
    top_k: usize,
    selector_rank: usize,
    anchor_token_id: u32,
    anchor_position: u64,
    sampling: SamplingParameters,
    keyed_seed: u64,
) -> Vec<u32> {
    if let Some(codebooks) = codebooks
        && selector_rank > 0
        && selector_projected.len() == proposal_slots * selector_rank
    {
        let keyed_noise = RequestKeyedNoise { seed: keyed_seed };
        let (noise, sampling_temperature): (Option<&dyn KeyedNoise>, f64) =
            if sampling.temperature > 0.0 {
                (Some(&keyed_noise), f64::from(sampling.temperature))
            } else {
                (None, 1.0)
            };
        let options = DraftTreeOptions {
            sampling_temperature,
            ..DraftTreeOptions::linear_causal_chain(proposal_slots)
        };
        let tree = select_host_linear_chain(
            &codebooks.predecessor,
            &codebooks.successor,
            &HostLinearChainInputs {
                depth: proposal_slots,
                candidate_count: top_k,
                rank: selector_rank,
                candidate_ids,
                unary_scores,
                projected: selector_projected,
                anchor_token_id,
                anchor_position,
            },
            &options,
            noise,
        );
        return tree.token_ids;
    }
    (0..proposal_slots)
        .map(|slot| candidate_ids[slot * top_k])
        .collect()
}

fn verify_linear_chain(
    draft_tokens: &[u32],
    distributions: &[FilteredTargetDistribution],
    anchor_position: u64,
    sampling: SamplingParameters,
    keyed_seed: u64,
) -> (Vec<u32>, usize) {
    let mut emitted = Vec::with_capacity(distributions.len());
    let mut accepted_draft_count = 0_usize;
    for (col, dist) in distributions.iter().enumerate() {
        let target_pick = if sampling.temperature == 0.0 {
            dist.argmax_token_id
        } else {
            let target_pos = anchor_position + 1 + col as u64;
            keyed_sample(
                keyed_seed,
                target_pos,
                &TargetDistribution {
                    token_ids: &dist.token_ids,
                    probabilities: &dist.probabilities,
                },
            )
            .unwrap_or(dist.argmax_token_id)
        };
        emitted.push(target_pick);
        if col < draft_tokens.len() && target_pick == draft_tokens[col] {
            accepted_draft_count += 1;
        } else {
            break;
        }
    }
    (emitted, accepted_draft_count)
}

#[cfg(test)]
#[path = "dflash_speculation_tests.rs"]
pub(crate) mod tests;
