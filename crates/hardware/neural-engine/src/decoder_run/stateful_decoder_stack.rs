//! Stateful multifunction Neural Engine decoder runner with zero-copy
//! IOSurface chaining between chunks, into the vocabulary output head, and
//! across banked long-context tiers (`8K -> 16K -> 32K -> 64K -> 128K`).
//!
//! Each chunk holds one persistent [`CoreMlState`] sized for the active
//! request's context tier and a matrix of `(tier_slots, token_count)`
//! functions sharing one deduplicated `weights/weight.bin`. Adjacent chunks
//! alias `layer_outputs` directly onto the next chunk's `hidden_states`, and
//! the final chunk's active-tier `reply_1` aliases directly onto the
//! vocabulary head's `final_hidden_states`.

use super::context_tier_plan::ContextTierLayout;
use super::locked_surface_sampling::SamplingParameters;
use super::metal_ternary_lm_head::MetalTernaryLmHead;
use super::packed_ternary_lexicon::PackedTernaryLexicon;
use super::rotary_position_cache::RotaryPositionCache;
use super::run_error::DecoderRunError;
pub use super::stateful_chunk_wiring::{
    LazyChunkBucketSpec, StatefulChunk, StatefulChunkBucket, VisualTokenSplice,
    load_lazy_chunk_bucket_spec,
};
use super::stateful_chunk_wiring::{
    alias_chunk_surfaces, collect_active_and_populated_state_names, collect_lazy_bucket_specs,
    copy_live_state_to_promoted_tier, has_resident_multi_token_bucket_for_tier,
    install_loaded_chunk_bucket_programs, invalidate_all_bucket_mask_syncs,
    is_bucket_loaded_across_chunks, load_bucket_specs_in_parallel, overwrite_visual_columns,
    resident_widths_descending_for_tier, sync_bucket_attention_masks,
    validate_chunk_tiers_and_widths,
};
use super::stateful_decoder_head::DecoderOutputHeadRunner;
pub use super::stateful_decoder_head::{
    LazyOutputHeadFunctionSpec, load_lazy_output_head_function_spec,
};
use super::token_sampling::SeededDraws;
use crate::core_ml::CoreMlGraphProgram;
use crate::documents::decoder_layer::attention_layer::{ROTARY_COSINES_NAME, ROTARY_SINES_NAME};
use crate::documents::decoder_layer::causal_attention::MASKED_SCORE;
use crate::documents::decoder_layer::deltanet_layer::{HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME};
use crate::documents::decoder_layer::feature_names::layer_feature_name;
use crate::documents::decoder_layer::stateful_decoder::{
    KEY_VALUE_STATE_PREFIX, SLOT_START_NAME, archive_kv_bank_location,
};
use crate::documents::vocabulary_head::FINAL_HIDDEN_STATES_NAME;
use crate::weights::half_precision::f32_to_f16_bits;

/// Shape, rotary, and context-tier parameters shared across every chunk in a
/// stateful decoder stack.
#[derive(Clone, Debug, PartialEq)]
pub struct StatefulStackConfig {
    pub hidden_channels: usize,
    pub lexicon_slice_count: usize,
    pub context_slots: usize,
    pub bank_slots: usize,
    pub context_tiers: Vec<usize>,
    pub rotary_pair_count: usize,
    pub rotary_base: f32,
}

impl StatefulStackConfig {
    fn tier_layout(&self) -> Result<ContextTierLayout, DecoderRunError> {
        let tiers = if self.context_tiers.is_empty() {
            vec![self.bank_slots]
        } else {
            self.context_tiers.clone()
        };
        let layout = ContextTierLayout::new(self.bank_slots, tiers)?;
        if layout.max_context_slots() != self.context_slots {
            return Err(DecoderRunError::InvalidContextTierLayout {
                reason: "largest context tier must equal context_slots",
            });
        }
        Ok(layout)
    }
}

/// Pure Neural Engine autoregressive decoder runner: stacked stateful chunks
/// chained zero-copy into the vocabulary output head with banked multi-tier
/// long-context attention (`8K -> 16K -> 32K -> 64K -> 128K`).
pub struct StatefulDecoderStack {
    pub(super) chunks: Vec<StatefulChunk>,
    pub(super) head_runner: DecoderOutputHeadRunner,
    pub(super) config: StatefulStackConfig,
    pub(super) tier_layout: ContextTierLayout,
    pub(super) widths_descending: Vec<usize>,
    pub(super) position: usize,
    pub(super) active_slot: usize,
    pub(super) filled_archive_banks: usize,
    pub(super) last_step_tier_slots: usize,
    aliased_output_head_tier_slots: usize,
    pub(super) context_mask_fp16: Vec<u16>,
    pub(super) archive_bank_mask_fp16: Vec<u16>,
    pub(super) rotary_cache: RotaryPositionCache,
    pub(super) prompt_scratch_fp16: Vec<u16>,
    single_hidden_scratch_fp16: Vec<u16>,
    pub(super) last_verify_state: Option<(usize, usize, usize)>,
}

impl StatefulDecoderStack {
    /// Validates chunk tier/width consistency, binds zero-copy IOSurface
    /// aliases between adjacent chunks and from the final chunk into
    /// `output_head`, and pre-allocates reusable host scratch buffers.
    pub fn new(
        mut chunks: Vec<StatefulChunk>,
        mut output_head: CoreMlGraphProgram,
        config: StatefulStackConfig,
    ) -> Result<Self, DecoderRunError> {
        let raw_tier_layout = config.tier_layout()?;
        let widths_descending = validate_chunk_tiers_and_widths(&chunks, &raw_tier_layout)?;
        let initial_floor_tier = chunks.first().map_or_else(
            || raw_tier_layout.base_tier_slots(),
            |chunk| chunk.state_tier_slots,
        );
        if chunks
            .iter()
            .any(|chunk| chunk.state_tier_slots != initial_floor_tier)
        {
            return Err(DecoderRunError::InvalidContextTierLayout {
                reason: "every chunk must start at the same initial state_tier_slots",
            });
        }
        let tier_layout = raw_tier_layout.with_floor_tier_slots(initial_floor_tier)?;
        alias_chunk_surfaces(&mut chunks, &mut output_head, initial_floor_tier)?;
        let max_width = widths_descending[0];
        let hidden_channels = config.hidden_channels;
        let masked_bits = f32_to_f16_bits(MASKED_SCORE);
        let rotary_cache =
            RotaryPositionCache::new(config.rotary_pair_count, config.rotary_base, max_width);
        let head_runner = DecoderOutputHeadRunner::new(output_head, config.lexicon_slice_count);
        Ok(Self {
            chunks,
            head_runner,
            config,
            widths_descending,
            position: 0,
            active_slot: 0,
            filled_archive_banks: 0,
            last_step_tier_slots: initial_floor_tier,
            aliased_output_head_tier_slots: initial_floor_tier,
            context_mask_fp16: vec![masked_bits; tier_layout.bank_slots()],
            archive_bank_mask_fp16: vec![masked_bits; tier_layout.max_archive_banks()],
            rotary_cache,
            prompt_scratch_fp16: vec![0_u16; hidden_channels * max_width],
            single_hidden_scratch_fp16: vec![0_u16; hidden_channels],
            last_verify_state: None,
            tier_layout,
        })
    }

    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    #[must_use]
    pub fn context_slots(&self) -> usize {
        self.tier_layout.max_context_slots()
    }

    #[must_use]
    pub fn bank_slots(&self) -> usize {
        self.tier_layout.bank_slots()
    }

    #[must_use]
    pub fn context_tiers(&self) -> &[usize] {
        self.tier_layout.tiers_ascending()
    }

    #[must_use]
    pub fn supported_widths(&self) -> &[usize] {
        &self.widths_descending
    }

    #[must_use]
    pub fn next_prefill_step_width(&self, remaining_tokens: usize) -> usize {
        self.tier_layout.next_prefill_step_width(
            &self.widths_descending,
            self.active_slot,
            remaining_tokens,
        )
    }

    /// Returns `true` when `tier_slots` already has at least one multi-token
    /// (`width > 1`) prefill bucket resident across all chunks.
    #[must_use]
    pub fn has_resident_multi_token_bucket_for_tier(&self, tier_slots: usize) -> bool {
        has_resident_multi_token_bucket_for_tier(&self.chunks, tier_slots)
    }

    /// Picks the next prefill step width using currently resident buckets when
    /// at least one multi-token bucket is already loaded for the active tier,
    /// avoiding synchronous stalls while wider buckets warm up in the background.
    #[must_use]
    pub fn next_resident_prefill_step_width(&self, remaining_tokens: usize) -> usize {
        let active_tier = self.active_tier_slots();
        if self.has_resident_multi_token_bucket_for_tier(active_tier) {
            let resident = resident_widths_descending_for_tier(&self.chunks, active_tier);
            return self.tier_layout.next_prefill_step_width(
                &resident,
                self.active_slot,
                remaining_tokens,
            );
        }
        self.next_prefill_step_width(remaining_tokens)
    }

    #[must_use]
    pub fn required_buckets_for_prompt(&self, prompt_len: usize) -> Vec<(usize, usize)> {
        self.tier_layout
            .required_buckets_for_prompt(&self.widths_descending, prompt_len)
    }

    /// Pre-sizes every chunk's `MLState` for an incoming request of
    /// `target_tokens` tokens (typically `prompt_len + 1`) at `position == 0`.
    ///
    /// For long prompts (`> bank_slots`), allocating the target tier's `MLState`
    /// upfront lets progressive prefill (`8K -> 16K -> 32K -> ...`) share one
    /// `MLState` zero-copy with zero state-to-state copying across tiers. When
    /// a short prompt follows a long prompt, this shrinks `MLState` back to the
    /// lightweight base tier so idle KV RAM is reclaimed immediately.
    pub fn prepare_for_target_context(
        &mut self,
        target_tokens: usize,
    ) -> Result<(), DecoderRunError> {
        if self.position != 0 {
            return Ok(());
        }
        let desired_tier = self.tier_layout.tier_for_token_count(target_tokens);
        if self.chunks[0].state_tier_slots == desired_tier {
            return Ok(());
        }
        self.allocate_fresh_state_for_tier(desired_tier)
    }

    pub(super) fn allocate_fresh_state_for_tier(
        &mut self,
        desired_tier: usize,
    ) -> Result<(), DecoderRunError> {
        let reply_bucket_index = self.bucket_index_or_error(desired_tier, 1)?;
        self.ensure_bucket_loaded(reply_bucket_index)?;
        for chunk in &mut self.chunks {
            let reply_program = chunk.buckets[reply_bucket_index].program()?;
            chunk.state = reply_program.new_state()?;
            chunk.state_tier_slots = desired_tier;
        }
        Ok(())
    }

    /// Zeroes every active and populated archive state in-place and resets
    /// position and masks to 0 so the next conversation starts clean.
    pub fn restart(&mut self) -> Result<(), DecoderRunError> {
        let bank_slots = self.tier_layout.bank_slots();
        let populated_archives = self.filled_archive_banks;
        for chunk in &mut self.chunks {
            let state_archives = self
                .tier_layout
                .archive_banks_for_tier(chunk.state_tier_slots);
            let names_to_zero = collect_active_and_populated_state_names(
                chunk,
                populated_archives,
                state_archives,
                bank_slots,
            );
            let name_refs: Vec<&str> = names_to_zero.iter().map(String::as_str).collect();
            chunk.state.zero_named(&name_refs)?;
        }
        self.position = 0;
        self.active_slot = 0;
        self.filled_archive_banks = 0;
        let masked_bits = f32_to_f16_bits(MASKED_SCORE);
        self.context_mask_fp16.fill(masked_bits);
        self.archive_bank_mask_fp16.fill(masked_bits);
        invalidate_all_bucket_mask_syncs(&mut self.chunks);
        Ok(())
    }

    /// Runs `token_ids` through the decoder stack using the largest supported
    /// prompt buckets first without straddling bank boundaries, returning the
    /// token width of the final step for [`Self::predict_head_from_last_step`].
    pub fn ingest_prompt_tokens(
        &mut self,
        token_ids: &[u32],
        lexicon: &PackedTernaryLexicon,
    ) -> Result<usize, DecoderRunError> {
        self.ingest_prompt_tokens_with_visual_splice(token_ids, lexicon, None)
    }

    /// Runs `token_ids` through the decoder stack using the largest supported
    /// prompt buckets first, overwriting every `image_pad_token_id` column in
    /// `chunk_00`'s hidden-state input with the next row of `visual_splice`.
    pub fn ingest_prompt_tokens_with_visual_splice(
        &mut self,
        token_ids: &[u32],
        lexicon: &PackedTernaryLexicon,
        mut visual_splice: Option<&mut VisualTokenSplice<'_>>,
    ) -> Result<usize, DecoderRunError> {
        if token_ids.is_empty() {
            return Ok(0);
        }
        self.check_capacity(token_ids.len())?;
        let mut cursor = 0_usize;
        let mut last_width = 0_usize;
        while cursor < token_ids.len() {
            let remaining = token_ids.len() - cursor;
            let step_width = self.next_resident_prefill_step_width(remaining);
            let element_count = self.config.hidden_channels * step_width;
            let step_tokens = &token_ids[cursor..cursor + step_width];
            lexicon.write_channel_major_meanings(
                step_tokens,
                &mut self.prompt_scratch_fp16[..element_count],
            )?;
            if let Some(splice) = visual_splice.as_deref_mut() {
                overwrite_visual_columns(
                    step_tokens,
                    self.config.hidden_channels,
                    &mut self.prompt_scratch_fp16[..element_count],
                    splice,
                )?;
            }
            self.run_width_step(step_width)?;
            cursor += step_width;
            last_width = step_width;
        }
        Ok(last_width)
    }

    /// Attaches an optional hybrid Metal GPU 2-bit ternary tied LM head
    /// (`#3481`). When `prefer` is true, vocabulary projection runs on Metal GPU;
    /// callers can toggle back to pure-ANE `output_head.mlmodelc` at any time
    /// via [`Self::set_prefer_metal_lm_head`].
    pub fn attach_metal_ternary_lm_head(&mut self, head: MetalTernaryLmHead, prefer: bool) {
        self.head_runner.attach_metal_lm_head(head, prefer);
    }

    /// Selects whether vocabulary projection uses the attached hybrid Metal GPU
    /// 2-bit LM head (`true`) or falls back to pure-ANE `output_head.mlmodelc`
    /// (`false`, e.g., when GPU is reserved by TTS, image gen, or another LLM).
    pub fn set_prefer_metal_lm_head(&mut self, prefer: bool) {
        self.head_runner.set_prefer_metal_lm_head(prefer);
    }

    /// Whether the next vocabulary projection will execute on the hybrid Metal
    /// GPU 2-bit LM head instead of `output_head.mlmodelc`.
    #[must_use]
    pub fn uses_metal_lm_head(&self) -> bool {
        self.head_runner.uses_metal_lm_head()
    }

    /// Runs the vocabulary output head on the last token produced by
    /// [`Self::ingest_prompt_tokens`]. When `last_step_width == 1` in pure-ANE
    /// mode, the final chunk's active-tier `reply_1` surface is aliased into
    /// `output_head` with zero host copy; in hybrid Metal mode or for wider
    /// buckets, only the single final column (4 KiB) is read from the locked
    /// output surface.
    pub fn predict_head_from_last_step(
        &mut self,
        last_step_width: usize,
    ) -> Result<(), DecoderRunError> {
        self.head_runner.predict_from_last_chunk(
            &self.chunks,
            self.last_step_tier_slots,
            last_step_width,
            &mut self.single_hidden_scratch_fp16,
        )
    }

    /// Samples one token directly from the active output head (locked ANE
    /// IOSurfaces or Metal shared fp16 logits buffer) after
    /// [`Self::predict_head_from_last_step`] or [`Self::step_decode_without_sampling`].
    pub fn sample_next_token(
        &self,
        sampling: SamplingParameters,
        draws: &mut SeededDraws,
    ) -> Result<u32, DecoderRunError> {
        self.head_runner.sample_next_token(sampling, draws)
    }

    /// Runs one autoregressive decode token through every chunk and the active
    /// output head, then samples the next token.
    pub fn step_decode_token(
        &mut self,
        token_id: u32,
        lexicon: &PackedTernaryLexicon,
        sampling: SamplingParameters,
        draws: &mut SeededDraws,
    ) -> Result<u32, DecoderRunError> {
        self.step_decode_without_sampling(token_id, lexicon)?;
        self.sample_next_token(sampling, draws)
    }

    /// Runs one decode token through all chunks and the active output head
    /// without sampling, useful when a test wants to inspect full fp32 logits.
    pub fn step_decode_without_sampling(
        &mut self,
        token_id: u32,
        lexicon: &PackedTernaryLexicon,
    ) -> Result<(), DecoderRunError> {
        self.check_capacity(1)?;
        lexicon.write_channel_major_meanings(
            &[token_id],
            &mut self.prompt_scratch_fp16[..self.config.hidden_channels],
        )?;
        self.run_width_step(1)?;
        self.head_runner.predict_from_last_chunk(
            &self.chunks,
            self.last_step_tier_slots,
            1,
            &mut self.single_hidden_scratch_fp16,
        )
    }

    /// Copies all vocabulary logits from the active output head into f32 for
    /// accuracy verification against the GPU reference.
    pub fn read_output_head_logits(&self) -> Result<Vec<f32>, DecoderRunError> {
        self.head_runner.read_logits_f32()
    }

    /// Checks `output_head` and returns the count of operations placed off the
    /// Neural Engine.
    pub fn output_head_operations_off_neural_engine(&mut self) -> Result<usize, DecoderRunError> {
        Ok(self
            .head_runner
            .ane_program_mut()
            .placement_report()?
            .operations_off_neural_engine()
            .len())
    }

    /// Loads (if deferred) and checks `(tier_slots, token_count)` across every
    /// chunk in parallel, returning the total count of operations placed off
    /// the Neural Engine.
    pub fn bucket_operations_off_neural_engine(
        &mut self,
        tier_slots: usize,
        token_count: usize,
    ) -> Result<usize, DecoderRunError> {
        let bucket_index = self.bucket_index_or_error(tier_slots, token_count)?;
        self.ensure_bucket_loaded(bucket_index)?;
        let mut programs: Vec<&mut CoreMlGraphProgram> = Vec::with_capacity(self.chunks.len());
        for chunk in &mut self.chunks {
            programs.push(chunk.buckets[bucket_index].program_mut()?);
        }
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(programs.len());
            for program in programs {
                handles.push(scope.spawn(move || {
                    let report = program.placement_report()?;
                    Ok::<usize, DecoderRunError>(report.operations_off_neural_engine().len())
                }));
            }
            let mut off_count = 0_usize;
            for handle in handles {
                off_count += handle.join().expect("placement check thread panicked")?;
            }
            Ok(off_count)
        })
    }

    /// Checks every declared function in every chunk (loading any deferred
    /// buckets first) plus `output_head` and returns the total count of
    /// operations placed off the Neural Engine.
    pub fn total_operations_off_neural_engine(&mut self) -> Result<usize, DecoderRunError> {
        let mut off_count = self.output_head_operations_off_neural_engine()?;
        let bucket_keys = self.chunks[0].bucket_keys();
        for (tier_slots, token_count) in bucket_keys {
            off_count += self.bucket_operations_off_neural_engine(tier_slots, token_count)?;
        }
        Ok(off_count)
    }

    /// Loads and zero-copy-aliases `bucket_index` across every chunk in
    /// parallel on first use, returning immediately once already resident.
    pub fn ensure_bucket_loaded(&mut self, bucket_index: usize) -> Result<(), DecoderRunError> {
        if is_bucket_loaded_across_chunks(&self.chunks, bucket_index) {
            return Ok(());
        }
        let specs = collect_lazy_bucket_specs(&self.chunks, bucket_index)?;
        let loaded_programs = load_bucket_specs_in_parallel(&specs)?;
        self.install_loaded_bucket(bucket_index, loaded_programs)
    }

    /// Collects lazy load descriptors for every distinct requested
    /// `(tier_slots, token_count)` bucket that is not yet resident, so callers
    /// can compile multiple buckets (and a vision tower) concurrently.
    pub fn unloaded_bucket_specs_for_tier_widths(
        &self,
        tier_widths: &[(usize, usize)],
    ) -> Result<Vec<(usize, Vec<LazyChunkBucketSpec>)>, DecoderRunError> {
        let mut pending = Vec::new();
        for &(tier_slots, width) in tier_widths {
            let Some(bucket_index) = self.chunks[0].bucket_index_for_tier(tier_slots, width) else {
                continue;
            };
            if is_bucket_loaded_across_chunks(&self.chunks, bucket_index) {
                continue;
            }
            if pending
                .iter()
                .any(|(seen_index, _)| *seen_index == bucket_index)
            {
                continue;
            }
            let specs = collect_lazy_bucket_specs(&self.chunks, bucket_index)?;
            pending.push((bucket_index, specs));
        }
        Ok(pending)
    }

    /// Installs programs loaded from [`Self::unloaded_bucket_specs_for_tier_widths`]
    /// into `bucket_index` and binds their zero-copy IOSurface aliases.
    pub fn install_loaded_bucket(
        &mut self,
        bucket_index: usize,
        loaded_programs: Vec<CoreMlGraphProgram>,
    ) -> Result<(), DecoderRunError> {
        install_loaded_chunk_bucket_programs(&mut self.chunks, bucket_index, false, loaded_programs)
    }

    pub(super) fn bucket_index_or_error(
        &self,
        tier_slots: usize,
        token_count: usize,
    ) -> Result<usize, DecoderRunError> {
        self.chunks[0]
            .bucket_index_for_tier(tier_slots, token_count)
            .ok_or(DecoderRunError::MissingTierBucket {
                tier_slots,
                token_count,
            })
    }

    pub(super) fn check_capacity(&self, add_tokens: usize) -> Result<(), DecoderRunError> {
        let max_slots = self.tier_layout.max_context_slots();
        if self.position.saturating_add(add_tokens) > max_slots {
            return Err(DecoderRunError::ContextFull {
                held_token_count: self.position,
                read_token_count: add_tokens,
                slot_count: max_slots,
            });
        }
        Ok(())
    }

    pub(super) fn ensure_state_supports_tier(
        &mut self,
        required_tier: usize,
    ) -> Result<(), DecoderRunError> {
        if self.chunks[0].state_tier_slots >= required_tier {
            return Ok(());
        }
        let reply_bucket_index = self.bucket_index_or_error(required_tier, 1)?;
        self.ensure_bucket_loaded(reply_bucket_index)?;
        let bank_slots = self.tier_layout.bank_slots();
        let populated_archives = self.filled_archive_banks;
        let new_archive_capacity = self.tier_layout.archive_banks_for_tier(required_tier);
        for chunk in &mut self.chunks {
            let old_archive_capacity = self
                .tier_layout
                .archive_banks_for_tier(chunk.state_tier_slots);
            let mut promoted_state = chunk.buckets[reply_bucket_index].program()?.new_state()?;
            copy_live_state_to_promoted_tier(
                chunk,
                &mut promoted_state,
                populated_archives,
                old_archive_capacity,
                new_archive_capacity,
                bank_slots,
            )?;
            chunk.state = promoted_state;
            chunk.state_tier_slots = required_tier;
        }
        Ok(())
    }

    fn ensure_output_head_aliased_to_tier(
        &mut self,
        tier_slots: usize,
        reply_bucket_index: usize,
    ) -> Result<(), DecoderRunError> {
        if self.aliased_output_head_tier_slots == tier_slots {
            return Ok(());
        }
        let last_chunk = self.chunks.last().ok_or(DecoderRunError::EmptyChunkStack)?;
        let last_reply_program = last_chunk.buckets[reply_bucket_index].program()?;
        self.head_runner.ane_program_mut().alias_input_to_output(
            FINAL_HIDDEN_STATES_NAME,
            last_reply_program,
            LAYER_OUTPUTS_NAME,
        )?;
        self.aliased_output_head_tier_slots = tier_slots;
        Ok(())
    }

    fn run_width_step(&mut self, step_width: usize) -> Result<(), DecoderRunError> {
        let active_tier = self
            .tier_layout
            .tier_for_filled_archives(self.filled_archive_banks);
        self.ensure_state_supports_tier(active_tier)?;
        let bucket_index = self.bucket_index_or_error(active_tier, step_width)?;
        self.ensure_bucket_loaded(bucket_index)?;
        if step_width == 1 {
            self.ensure_output_head_aliased_to_tier(active_tier, bucket_index)?;
        }
        let element_count = self.config.hidden_channels * step_width;
        self.chunks[0].buckets[bucket_index]
            .program_mut()?
            .write_input(
                HIDDEN_STATES_NAME,
                &self.prompt_scratch_fp16[..element_count],
            )?;
        self.run_chunks_for_step(false, bucket_index, active_tier, step_width)?;
        for slot in &mut self.context_mask_fp16[self.active_slot..self.active_slot + step_width] {
            *slot = 0;
        }
        self.position += step_width;
        self.active_slot += step_width;
        self.last_step_tier_slots = active_tier;
        self.roll_over_active_bank_if_full()
    }

    pub(super) fn roll_over_active_bank_if_full(&mut self) -> Result<(), DecoderRunError> {
        let bank_slots = self.tier_layout.bank_slots();
        if self.active_slot < bank_slots
            || self.filled_archive_banks >= self.tier_layout.max_archive_banks()
        {
            return Ok(());
        }
        let target_archive_index = self.filled_archive_banks;
        let next_tier = self
            .tier_layout
            .tier_for_filled_archives(target_archive_index + 1);
        self.ensure_state_supports_tier(next_tier)?;
        let state_archive_capacity = self
            .tier_layout
            .archive_banks_for_tier(self.chunks[0].state_tier_slots);
        for chunk in &mut self.chunks {
            if !chunk.has_attention {
                continue;
            }
            for &layer_index in &chunk.attention_layer_indices {
                let active_kv_name = layer_feature_name(KEY_VALUE_STATE_PREFIX, layer_index);
                let (archive_state_name, destination_row_offset) = archive_kv_bank_location(
                    layer_index,
                    target_archive_index,
                    state_archive_capacity,
                    bank_slots,
                );
                chunk.state.copy_rows_within(
                    &active_kv_name,
                    0,
                    &archive_state_name,
                    destination_row_offset,
                    bank_slots,
                )?;
                chunk.state.zero_named(&[active_kv_name.as_str()])?;
            }
        }
        self.archive_bank_mask_fp16[target_archive_index] = 0;
        self.filled_archive_banks += 1;
        self.active_slot = 0;
        self.context_mask_fp16.fill(f32_to_f16_bits(MASKED_SCORE));
        invalidate_all_bucket_mask_syncs(&mut self.chunks);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_attention_step_inputs(
    bucket: &mut StatefulChunkBucket,
    cosines_fp16: &[u16],
    sines_fp16: &[u16],
    active_slot: usize,
    context_mask_fp16: &[u16],
    filled_archive_banks: usize,
    active_archive_mask: &[u16],
    slot_start: &[i32; 1],
) -> Result<(), DecoderRunError> {
    let program = bucket.program_mut()?;
    program.write_input(ROTARY_COSINES_NAME, cosines_fp16)?;
    program.write_input(ROTARY_SINES_NAME, sines_fp16)?;
    program.write_int32_input(SLOT_START_NAME, slot_start)?;
    sync_bucket_attention_masks(
        bucket,
        active_slot,
        context_mask_fp16,
        filled_archive_banks,
        active_archive_mask,
    )
}

#[cfg(test)]
#[path = "stateful_decoder_stack_tests.rs"]
mod tests;
