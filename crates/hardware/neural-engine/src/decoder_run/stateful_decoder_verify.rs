//! Pure-ANE speculative verification (`verify_<W>`), parallel DeltaNet
//! algebraic state commit, draft tap extraction, and multifunction output-head
//! dispatch on [`StatefulDecoderStack`] (issue #3506).

use super::locked_surface_sampling::{FilteredTargetDistribution, SamplingParameters};
use super::packed_ternary_lexicon::PackedTernaryLexicon;
use super::run_error::DecoderRunError;
use super::stateful_chunk_wiring::{
    LazyChunkBucketSpec, install_loaded_chunk_bucket_programs, load_bucket_specs_in_parallel,
};
use super::stateful_decoder_head::LazyOutputHeadFunctionSpec;
use super::stateful_decoder_stack::{StatefulDecoderStack, write_attention_step_inputs};
use crate::core_ml::CoreMlGraphProgram;
use crate::documents::decoder_layer::deltanet_commit::commit_verified_deltanet_chunk_state_with_names;
use crate::documents::decoder_layer::deltanet_layer::HIDDEN_STATES_NAME;
use crate::documents::decoder_layer::stateful_decoder::DRAFT_TAPS_OUTPUT_NAME;

impl StatefulDecoderStack {
    /// Registers lazy multifunction `verify_<W>` and `draft_<W-1>` output-head
    /// descriptors for pure-ANE DFlash2 speculative decoding.
    pub fn configure_speculative_heads(
        &mut self,
        verify_spec: LazyOutputHeadFunctionSpec,
        draft_spec: LazyOutputHeadFunctionSpec,
    ) {
        self.head_runner
            .configure_speculative_functions(verify_spec, draft_spec);
    }

    /// Returns `true` when both `verify_<W>` and `draft_<W-1>` output-head
    /// functions are already loaded in memory.
    #[must_use]
    pub fn are_speculative_heads_loaded(&self) -> bool {
        self.head_runner.are_speculative_heads_loaded()
    }

    /// Returns the context-slot tier currently active for this stack.
    #[must_use]
    pub fn active_tier_slots(&self) -> usize {
        self.tier_layout
            .tier_for_filled_archives(self.filled_archive_banks)
    }

    /// Returns `true` when `verify_width` can run on the current active bank
    /// AND every chunk's `verify_<verify_width>` program for the active tier
    /// is already resident (so executing a speculative round will not block on
    /// cold Core ML specialization).
    #[must_use]
    pub fn is_verify_block_resident(&self, verify_width: usize) -> bool {
        if !self.can_verify_block(verify_width) {
            return false;
        }
        let active_tier = self.active_tier_slots();
        let Some(verify_idx) =
            self.chunks[0].verify_bucket_index_for_tier(active_tier, verify_width)
        else {
            return false;
        };
        self.chunks
            .iter()
            .all(|chunk| chunk.verify_buckets[verify_idx].is_loaded())
    }

    /// Returns unloaded `(verify_<W>, draft_<W-1>)` output-head specs so
    /// callers can pre-compile them alongside decoder buckets with progress.
    #[must_use]
    pub fn unloaded_speculative_head_specs(
        &self,
    ) -> (
        Option<LazyOutputHeadFunctionSpec>,
        Option<LazyOutputHeadFunctionSpec>,
    ) {
        self.head_runner.unloaded_speculative_head_specs()
    }

    /// Installs pre-compiled speculative output-head functions (`verify_<W>`
    /// and/or `draft_<W-1>`) loaded externally.
    pub fn install_loaded_speculative_heads(
        &mut self,
        verify_head: Option<CoreMlGraphProgram>,
        draft_head: Option<CoreMlGraphProgram>,
    ) {
        self.head_runner
            .install_loaded_speculative_heads(verify_head, draft_head);
    }

    /// Collects lazy load descriptors for every distinct requested `tier_slots`
    /// whose speculative `verify_<verify_width>` bucket is not yet resident.
    pub fn unloaded_verify_bucket_specs_for_tiers(
        &self,
        tiers: &[usize],
        verify_width: usize,
    ) -> Result<Vec<(usize, Vec<LazyChunkBucketSpec>)>, DecoderRunError> {
        let mut pending = Vec::new();
        if self.chunks.is_empty() {
            return Ok(pending);
        }
        for &tier_slots in tiers {
            let Some(verify_idx) =
                self.chunks[0].verify_bucket_index_for_tier(tier_slots, verify_width)
            else {
                continue;
            };
            if self
                .chunks
                .iter()
                .all(|chunk| chunk.verify_buckets[verify_idx].is_loaded())
            {
                continue;
            }
            if pending.iter().any(|(seen, _)| *seen == verify_idx) {
                continue;
            }
            let specs = self.collect_verify_bucket_specs(verify_idx)?;
            pending.push((verify_idx, specs));
        }
        Ok(pending)
    }

    /// Installs pre-compiled `verify_<W>` programs into `verify_bucket_index`
    /// and binds their zero-copy inter-chunk IOSurface aliases.
    pub fn install_loaded_verify_bucket(
        &mut self,
        verify_bucket_index: usize,
        loaded_programs: Vec<CoreMlGraphProgram>,
    ) -> Result<(), DecoderRunError> {
        install_loaded_chunk_bucket_programs(
            &mut self.chunks,
            verify_bucket_index,
            true,
            loaded_programs,
        )
    }

    /// Total number of tapped target layers across all chunks (`0` when no
    /// drafter taps were compiled into this bundle).
    #[must_use]
    pub fn total_draft_tap_count(&self) -> usize {
        self.chunks.iter().map(|chunk| chunk.draft_tap_count).sum()
    }

    /// Returns `true` when `verify_width` can run on the current active bank
    /// without straddling a bank boundary or exceeding `context_slots`.
    #[must_use]
    pub fn can_verify_block(&self, verify_width: usize) -> bool {
        if verify_width < 2
            || self.chunks.is_empty()
            || self.position.saturating_add(verify_width) > self.tier_layout.max_context_slots()
            || self.active_slot.saturating_add(verify_width) > self.tier_layout.bank_slots()
        {
            return false;
        }
        let active_tier = self
            .tier_layout
            .tier_for_filled_archives(self.filled_archive_banks);
        self.chunks[0]
            .verify_bucket_index_for_tier(active_tier, verify_width)
            .is_some()
    }

    /// Runs `output_head.mlmodelc`'s `draft_<W-1>` function on the drafter's
    /// `proposal_hidden_fp16` (`[H, W-1]`) and returns row-major `[W-1, top_k]`
    /// candidate token IDs and unary logit scores.
    pub fn run_draft_output_head_top_k(
        &mut self,
        proposal_hidden_fp16: &[u16],
        proposal_slots: usize,
        top_k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), DecoderRunError> {
        self.head_runner
            .predict_draft_top_k_candidates(proposal_hidden_fp16, proposal_slots, top_k)
    }

    /// Runs `output_head.mlmodelc`'s `draft_<W-1>` function directly on the
    /// output IOSurface of `drafter_program` (`draft_round_<W>`) via zero-copy
    /// IOSurface aliasing and returns row-major `[W-1, top_k]` candidate token
    /// IDs and unary logit scores.
    pub fn run_draft_output_head_from_aliased_drafter(
        &mut self,
        drafter_program: &CoreMlGraphProgram,
        proposal_slots: usize,
        top_k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), DecoderRunError> {
        self.head_runner.predict_draft_top_k_from_aliased_producer(
            drafter_program,
            proposal_slots,
            top_k,
        )
    }

    /// Reads `draft_taps` emitted by the most recent non-verify step of width
    /// `step_width` into `taps_out` (one `[hidden_channels * step_width]` buffer
    /// per tapped target layer, in layer order).
    pub fn read_last_step_draft_taps(
        &self,
        step_width: usize,
        taps_out: &mut Vec<Vec<u16>>,
    ) -> Result<(), DecoderRunError> {
        if self.total_draft_tap_count() == 0 {
            return Ok(());
        }
        let bucket_index = self.bucket_index_or_error(self.last_step_tier_slots, step_width)?;
        self.read_draft_taps_prefix_from_chunks(false, bucket_index, step_width, taps_out)
    }

    /// Runs one speculative `verify_<W>` pass over `block_tokens` (`len == W`)
    /// without committing DeltaNet state, advancing `position`, or copying tap
    /// outputs yet, returning per-column target distributions.
    ///
    /// Callers follow up with [`Self::commit_verified_prefix_and_read_taps`] (or
    /// [`Self::commit_verified_prefix`]) once the accepted prefix length `1..=W`
    /// is known, avoiding copying rejected draft columns out of IOSurfaces.
    pub fn step_verify_block_distributions_only(
        &mut self,
        block_tokens: &[u32],
        lexicon: &PackedTernaryLexicon,
        sampling: SamplingParameters,
    ) -> Result<Vec<FilteredTargetDistribution>, DecoderRunError> {
        let verify_width = block_tokens.len();
        self.check_capacity(verify_width)?;
        let active_tier = self
            .tier_layout
            .tier_for_filled_archives(self.filled_archive_banks);
        self.ensure_state_supports_tier(active_tier)?;
        let verify_bucket_index = self.chunks[0]
            .verify_bucket_index_for_tier(active_tier, verify_width)
            .ok_or(DecoderRunError::MissingTierBucket {
                tier_slots: active_tier,
                token_count: verify_width,
            })?;
        self.ensure_verify_bucket_loaded(verify_bucket_index)?;

        let element_count = self.config.hidden_channels * verify_width;
        lexicon.write_channel_major_meanings(
            block_tokens,
            &mut self.prompt_scratch_fp16[..element_count],
        )?;
        self.chunks[0].verify_buckets[verify_bucket_index]
            .program_mut()?
            .write_input(
                HIDDEN_STATES_NAME,
                &self.prompt_scratch_fp16[..element_count],
            )?;
        self.run_chunks_for_step(true, verify_bucket_index, active_tier, verify_width)?;

        let last_verify_program = self
            .chunks
            .last()
            .ok_or(DecoderRunError::EmptyChunkStack)?
            .verify_buckets[verify_bucket_index]
            .program()?;
        let distributions = self.head_runner.predict_verify_and_extract_distributions(
            last_verify_program,
            active_tier,
            verify_width,
            sampling,
        )?;
        self.last_verify_state = Some((verify_bucket_index, verify_width, active_tier));
        Ok(distributions)
    }

    /// Runs one speculative `verify_<W>` pass over `block_tokens` (`len == W`)
    /// without committing DeltaNet state or advancing `position`, returning
    /// per-column target distributions and populating `taps_out` with all `W`
    /// columns of `draft_taps`.
    pub fn step_verify_block_and_distributions(
        &mut self,
        block_tokens: &[u32],
        lexicon: &PackedTernaryLexicon,
        sampling: SamplingParameters,
        taps_out: &mut Vec<Vec<u16>>,
    ) -> Result<Vec<FilteredTargetDistribution>, DecoderRunError> {
        let verify_width = block_tokens.len();
        let distributions =
            self.step_verify_block_distributions_only(block_tokens, lexicon, sampling)?;
        let (verify_bucket_index, _, _) =
            self.last_verify_state.expect("verify state just recorded");
        self.read_draft_taps_prefix_from_chunks(true, verify_bucket_index, verify_width, taps_out)?;
        Ok(distributions)
    }

    /// Commits the accepted prefix `1..=verify_width` into DeltaNet `MLState`
    /// and reads only the `accepted_count` accepted columns of `draft_taps`
    /// directly from locked chunk output IOSurfaces into `taps_out`.
    pub fn commit_verified_prefix_and_read_taps(
        &mut self,
        accepted_count: usize,
        taps_out: &mut Vec<Vec<u16>>,
    ) -> Result<(), DecoderRunError> {
        let (verify_bucket_index, _, _) =
            self.last_verify_state
                .ok_or(DecoderRunError::MissingNamedFeature {
                    feature_name: "pending verify state".to_owned(),
                })?;
        self.read_draft_taps_prefix_from_chunks(
            true,
            verify_bucket_index,
            accepted_count,
            taps_out,
        )?;
        self.commit_verified_prefix(accepted_count)
    }

    /// Commits the accepted prefix `1..=verify_width` from the immediately
    /// preceding [`Self::step_verify_block_and_distributions`] into every
    /// chunk's DeltaNet `MLState` in parallel, then advances `position`,
    /// `active_slot`, and `context_mask_fp16`.
    pub fn commit_verified_prefix(&mut self, accepted_count: usize) -> Result<(), DecoderRunError> {
        let Some((verify_bucket_index, verify_width, active_tier)) = self.last_verify_state.take()
        else {
            return Err(DecoderRunError::MissingNamedFeature {
                feature_name: "pending verify state".to_owned(),
            });
        };
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.chunks.len());
            for chunk in &mut self.chunks {
                handles.push(scope.spawn(move || {
                    let Some(deltanet_shape) = chunk.deltanet_shape else {
                        return Ok::<(), DecoderRunError>(());
                    };
                    let Some(scratch) = chunk.commit_scratch.as_mut() else {
                        return Ok(());
                    };
                    let verify_program = chunk.verify_buckets[verify_bucket_index].program()?;
                    commit_verified_deltanet_chunk_state_with_names(
                        verify_program,
                        &mut chunk.state,
                        deltanet_shape,
                        &chunk.deltanet_commit_names,
                        verify_width,
                        accepted_count,
                        scratch,
                    )?;
                    Ok(())
                }));
            }
            for handle in handles {
                handle
                    .join()
                    .expect("DeltaNet verify commit thread panicked")?;
            }
            Ok::<(), DecoderRunError>(())
        })?;
        for slot in &mut self.context_mask_fp16[self.active_slot..self.active_slot + accepted_count]
        {
            *slot = 0;
        }
        self.position += accepted_count;
        self.active_slot += accepted_count;
        self.last_step_tier_slots = active_tier;
        self.roll_over_active_bank_if_full()
    }

    pub(super) fn run_chunks_for_step(
        &mut self,
        is_verify_bucket: bool,
        bucket_index: usize,
        active_tier: usize,
        step_width: usize,
    ) -> Result<(), DecoderRunError> {
        let (cosines_fp16, sines_fp16) = self.rotary_cache.tables_fp16(self.position, step_width);
        let slot_start = [self.active_slot as i32];
        let tier_archive_count = self.tier_layout.archive_banks_for_tier(active_tier);
        let active_archive_mask = &self.archive_bank_mask_fp16[..tier_archive_count];
        for chunk in &mut self.chunks {
            let has_attention = chunk.has_attention;
            let bucket = if is_verify_bucket {
                &mut chunk.verify_buckets[bucket_index]
            } else {
                &mut chunk.buckets[bucket_index]
            };
            if has_attention {
                write_attention_step_inputs(
                    bucket,
                    cosines_fp16,
                    sines_fp16,
                    self.active_slot,
                    &self.context_mask_fp16,
                    self.filled_archive_banks,
                    active_archive_mask,
                    &slot_start,
                )?;
            }
            bucket.program_mut()?.predict_with_state(&mut chunk.state)?;
        }
        Ok(())
    }

    fn ensure_verify_bucket_loaded(
        &mut self,
        verify_bucket_index: usize,
    ) -> Result<(), DecoderRunError> {
        let all_loaded = self
            .chunks
            .iter()
            .all(|chunk| chunk.verify_buckets[verify_bucket_index].is_loaded());
        if all_loaded {
            return Ok(());
        }
        let specs = self.collect_verify_bucket_specs(verify_bucket_index)?;
        let loaded_programs = load_bucket_specs_in_parallel(&specs)?;
        self.install_loaded_verify_bucket(verify_bucket_index, loaded_programs)
    }

    fn collect_verify_bucket_specs(
        &self,
        verify_bucket_index: usize,
    ) -> Result<Vec<LazyChunkBucketSpec>, DecoderRunError> {
        self.chunks
            .iter()
            .map(|chunk| {
                chunk.verify_buckets[verify_bucket_index]
                    .lazy_spec
                    .clone()
                    .ok_or(DecoderRunError::MissingTierBucket {
                        tier_slots: chunk.verify_buckets[verify_bucket_index].tier_slots,
                        token_count: chunk.verify_buckets[verify_bucket_index].token_count,
                    })
            })
            .collect()
    }

    /// Reads the leading `keep_columns` (`1..=bucket_width`) of `draft_taps`
    /// directly from locked chunk IOSurfaces into `taps_out` in a single pass
    /// with zero temporary `chunk_buf` allocation.
    fn read_draft_taps_prefix_from_chunks(
        &self,
        is_verify_bucket: bool,
        bucket_index: usize,
        keep_columns: usize,
        taps_out: &mut Vec<Vec<u16>>,
    ) -> Result<(), DecoderRunError> {
        let total_taps = self.total_draft_tap_count();
        if total_taps == 0 {
            return Ok(());
        }
        let hidden = self.config.hidden_channels;
        let per_tap_len = hidden * keep_columns;
        taps_out.resize_with(total_taps, Vec::new);
        let mut global_tap = 0_usize;
        for chunk in &self.chunks {
            if chunk.draft_tap_count == 0 {
                continue;
            }
            let bucket = if is_verify_bucket {
                &chunk.verify_buckets[bucket_index]
            } else {
                &chunk.buckets[bucket_index]
            };
            let locked = bucket
                .program()?
                .lock_output_surface(DRAFT_TAPS_OUTPUT_NAME)?;
            for local_tap in 0..chunk.draft_tap_count {
                let dst = &mut taps_out[global_tap];
                dst.clear();
                dst.reserve(per_tap_len);
                let row_base = local_tap * hidden;
                for ch in 0..hidden {
                    let row = locked.fp16_row(row_base + ch);
                    dst.extend_from_slice(&row[..keep_columns]);
                }
                global_tap += 1;
            }
        }
        Ok(())
    }
}
