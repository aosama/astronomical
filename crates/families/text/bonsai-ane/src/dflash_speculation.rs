//! Pure-ANE DFlash2 speculative decoding runtime for `bonsai-ane` (issue #3506).
//!
//! Coordinates lazy loading of `drafter.mlmodelc` + host Q8 `selector_codebooks.bin`,
//! prompt-tail tap buffering, linear-chain candidate selection via `engine-core`,
//! `verify_<W>` execution on `StatefulDecoderStack`, lossless `keyed_sample`
//! verification, parallel NEON DeltaNet state commit, and Observatory drafting
//! telemetry — all with `0.0 GB` GPU memory.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Instant;

use engine_core::speculative_decoding::dflash_drafter::{
    DraftTreeOptions, HostLinearChainInputs, HostQ8Codebook, KeyedNoise, select_host_linear_chain,
};
use engine_core::speculative_decoding::keyed_sampling::{RequestKeyedNoise, keyed_sample};
use engine_core::speculative_decoding::verification_decision::TargetDistribution;
use ipc_protocol::RequestDraftingStatistics;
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
/// Defers loading `drafter.mlmodelc` and `selector_codebooks.bin` until the
/// first speculative decode round so initial model startup stays fast.
pub struct BonsaiAneDrafterState {
    bundle_directory: PathBuf,
    manifest: BonsaiAneDrafterManifest,
    runner: Option<DFlashDrafterRunner>,
    codebooks: Option<HostSelectorCodebooks>,
    block_embeddings_scratch: Vec<u16>,
    verify_taps_scratch: Vec<Vec<u16>>,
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
            verify_taps_scratch: Vec::new(),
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

/// Per-request speculative decoding state: buffered prompt/round taps, queued
/// verified tokens waiting for per-tick emission, payoff guard, and telemetry.
pub(crate) struct AneSpeculationSession {
    keyed_seed: u64,
    hidden_channels: usize,
    sliding_window: usize,
    tap_count: usize,
    /// Buffered channel-major taps `[tap][H * pending_token_count]` waiting to
    /// be ingested via `ingest_context_64` or passed into `draft_round_<W>`.
    pending_taps: Vec<Vec<u16>>,
    pending_token_count: usize,
    first_pending_position: usize,
    drafter_initialized: bool,
    queued_tokens: VecDeque<u32>,
    payoff: AneSpeculationPayoff,
    statistics: RequestDraftingStatistics,
}

impl AneSpeculationSession {
    #[must_use]
    pub(crate) fn new(keyed_seed: u64, manifest: &BonsaiAneDrafterManifest) -> Self {
        let tap_count = manifest.target_layer_ids.len();
        Self {
            keyed_seed,
            hidden_channels: manifest.hidden_channels,
            sliding_window: manifest.sliding_window,
            tap_count,
            pending_taps: vec![Vec::new(); tap_count],
            pending_token_count: 0,
            first_pending_position: 0,
            drafter_initialized: false,
            queued_tokens: VecDeque::new(),
            payoff: AneSpeculationPayoff::new(),
            statistics: RequestDraftingStatistics::NONE,
        }
    }

    #[must_use]
    pub(crate) fn statistics(&self) -> RequestDraftingStatistics {
        self.statistics
    }

    /// Withdraws queued speculative tokens that will not be emitted because the
    /// reply ended on EOS or `max_output_tokens`.
    pub(crate) fn discard_queued_tokens(&mut self) {
        let unused = u32::try_from(self.queued_tokens.len()).unwrap_or(u32::MAX);
        self.queued_tokens.clear();
        if unused > 0 {
            self.statistics.withdraw_unsent_accepted_tokens(unused);
        }
    }

    #[must_use]
    pub(crate) fn pop_queued_token(&mut self) -> Option<u32> {
        self.queued_tokens.pop_front()
    }

    /// Records target taps for `[step_first_position .. step_first_position + step_width)`
    /// produced by a prompt prefill or fallback `reply_1` step.
    pub(crate) fn record_step_taps(
        &mut self,
        stack: &StatefulDecoderStack,
        step_first_position: usize,
        step_width: usize,
        total_prompt_len: usize,
    ) -> Result<(), DecoderRunError> {
        if self.tap_count == 0 || step_width == 0 {
            return Ok(());
        }
        // Skip early prompt chunks that fall entirely before the drafter's sliding window.
        let prompt_tail_start = total_prompt_len.saturating_sub(self.sliding_window);
        if total_prompt_len > 0 && step_first_position + step_width <= prompt_tail_start {
            return Ok(());
        }
        let mut step_taps = Vec::new();
        stack.read_last_step_draft_taps(step_width, &mut step_taps)?;
        if step_taps.len() != self.tap_count {
            return Ok(());
        }
        self.append_channel_major_taps(&step_taps, step_first_position, step_width);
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
        if !self.drafter_initialized && self.pending_token_count == 0 {
            return false;
        }
        stack.can_verify_block(block_size)
    }

    /// Notes one plain `reply_1` fallback token and its wall-clock latency,
    /// returning `true` when tap capture is needed to warm up the upcoming
    /// re-probe round.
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

        let (round_taps_len, round_taps_storage) = self.sync_pending_taps_into_drafter(drafter)?;
        let mut block_tokens = vec![mask_token_id; block_size];
        block_tokens[0] = anchor_token_id;
        lexicon
            .write_channel_major_meanings(&block_tokens, &mut drafter.block_embeddings_scratch)
            .map_err(DecoderRunError::from)?;

        let round_tap_refs: Vec<&[u16]> = round_taps_storage.iter().map(Vec::as_slice).collect();
        let runner = drafter.runner.as_mut().expect("drafter runner loaded");
        let draft_out = runner.draft_round(
            &round_tap_refs,
            round_taps_len,
            &drafter.block_embeddings_scratch,
        )?;
        self.drafter_initialized = true;

        let (candidate_ids, unary_scores) = stack.run_draft_output_head_top_k(
            &draft_out.proposal_hidden_fp16,
            proposal_slots,
            top_k,
        )?;
        let draft_tokens = select_linear_draft_tokens(
            drafter.codebooks.as_ref(),
            &candidate_ids,
            &unary_scores,
            &draft_out.selector_projected_f32,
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
        let distributions = stack.step_verify_block_and_distributions(
            &verify_tokens,
            lexicon,
            sampling,
            &mut drafter.verify_taps_scratch,
        )?;
        let (emitted_chain, accepted_draft_count) = verify_linear_chain(
            &draft_tokens,
            &distributions,
            anchor_position,
            sampling,
            self.keyed_seed,
        );
        let committed_count = accepted_draft_count + 1;
        stack.commit_verified_prefix(committed_count)?;

        self.record_verified_taps(
            &drafter.verify_taps_scratch,
            anchor_position as usize,
            block_size,
            committed_count,
        );
        // Exclude one-time lazy Core ML specialization latency on the very first
        // round of a freshly loaded model from the steady-state EWMA.
        let round_elapsed_ms = if was_cold {
            0.0
        } else {
            round_started.elapsed().as_secs_f64() * 1_000.0
        };
        self.record_round_stats(proposal_slots, accepted_draft_count, round_elapsed_ms);

        let mut iter = emitted_chain.into_iter();
        let first_emitted = iter.next().expect("verify always produces >= 1 token");
        self.queued_tokens.extend(iter);
        Ok(first_emitted)
    }

    /// Synchronizes any buffered pending taps into `drafter`:
    /// - If `pending_token_count <= block_size` and positions are already aligned
    ///   with `drafter.next_context_position()`, passes them straight into
    ///   `draft_round_<W>` (zero extra `ingest_context_64` dispatch!).
    /// - Otherwise ingests them via `ingest_context_64` and passes `0` new rows
    ///   to `draft_round_<W>`.
    fn sync_pending_taps_into_drafter(
        &mut self,
        drafter: &mut BonsaiAneDrafterState,
    ) -> Result<(usize, Vec<Vec<u16>>), AneSpeculationError> {
        let block_size = drafter.manifest.block_size;
        let runner = drafter.runner.as_mut().expect("drafter runner loaded");
        if self.pending_token_count == 0 {
            return Ok((0, Vec::new()));
        }
        let is_contiguous = self.drafter_initialized
            && runner.next_context_position() == self.first_pending_position;
        if is_contiguous && self.pending_token_count <= block_size {
            let len = self.pending_token_count;
            let taps = std::mem::replace(&mut self.pending_taps, vec![Vec::new(); self.tap_count]);
            self.pending_token_count = 0;
            self.first_pending_position += len;
            return Ok((len, taps));
        }
        if !is_contiguous {
            runner.reset(self.first_pending_position)?;
        }
        let tap_refs: Vec<&[u16]> = self.pending_taps.iter().map(Vec::as_slice).collect();
        runner.ingest_context_taps(&tap_refs, self.pending_token_count)?;
        self.drafter_initialized = true;
        self.first_pending_position += self.pending_token_count;
        self.pending_token_count = 0;
        for buf in &mut self.pending_taps {
            buf.clear();
        }
        Ok((0, Vec::new()))
    }

    fn append_channel_major_taps(
        &mut self,
        incoming: &[Vec<u16>],
        incoming_first_pos: usize,
        incoming_width: usize,
    ) {
        let is_contiguous = self.pending_token_count > 0
            && self.first_pending_position + self.pending_token_count == incoming_first_pos;
        if !is_contiguous {
            self.first_pending_position = incoming_first_pos;
            self.pending_token_count = 0;
            for buf in &mut self.pending_taps {
                buf.clear();
            }
        }
        let old_w = self.pending_token_count;
        let new_w = old_w + incoming_width;
        let keep_w = new_w.min(self.sliding_window);
        let drop_w = new_w - keep_w;
        for (tap_idx, dst) in self.pending_taps.iter_mut().enumerate() {
            let src = &incoming[tap_idx];
            let mut merged = Vec::with_capacity(self.hidden_channels * keep_w);
            for ch in 0..self.hidden_channels {
                let old_row = if old_w > 0 {
                    &dst[ch * old_w..(ch + 1) * old_w]
                } else {
                    &[]
                };
                let src_row = &src[ch * incoming_width..(ch + 1) * incoming_width];
                if drop_w < old_w {
                    merged.extend_from_slice(&old_row[drop_w..]);
                    merged.extend_from_slice(src_row);
                } else {
                    merged.extend_from_slice(&src_row[drop_w - old_w..]);
                }
            }
            *dst = merged;
        }
        self.first_pending_position += drop_w;
        self.pending_token_count = keep_w;
    }

    fn record_verified_taps(
        &mut self,
        verify_taps: &[Vec<u16>],
        first_position: usize,
        verify_width: usize,
        committed_count: usize,
    ) {
        if verify_taps.len() != self.tap_count {
            return;
        }
        self.first_pending_position = first_position;
        self.pending_token_count = committed_count;
        for (tap_idx, dst) in self.pending_taps.iter_mut().enumerate() {
            let src = &verify_taps[tap_idx];
            dst.clear();
            dst.reserve(self.hidden_channels * committed_count);
            for ch in 0..self.hidden_channels {
                let row_start = ch * verify_width;
                dst.extend_from_slice(&src[row_start..row_start + committed_count]);
            }
        }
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
