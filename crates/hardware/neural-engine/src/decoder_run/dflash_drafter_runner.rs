//! Pure-ANE runtime runner for a multifunction DFlash2 drafter package
//! (`drafter.mlmodelc`, issue #3506).
//!
//! Manages the persistent slot-major `MLState` KV caches (`drafter_kv_<L>`)
//! shared between `ingest_context_<C>` and `draft_round_<W>`, builds exact
//! per-block sliding-window masks, and compacts the KV ring buffer via
//! `CoreMlState::copy_rows_within` whenever a long reply approaches the end
//! of `kv_slot_count`.

use std::path::Path;

use super::dflash_drafter_prefix::{
    DrafterPrefixHistory, copy_padded_channel_major_tap_slice, populate_sliding_window_mask,
    reset_dirty_context_masks, validate_tap_slice_dimensions,
};
use super::rotary_position_cache::RotaryPositionCache;
use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, CoreMlProgramError, CoreMlState};
use crate::documents::decoder_layer::causal_attention::MASKED_SCORE;
use crate::documents::dflash_drafter::{
    DFlashDrafterError, DFlashDrafterShape, DRAFTER_BLOCK_EMBEDDINGS_NAME,
    DRAFTER_BLOCK_ROTARY_COSINES_NAME, DRAFTER_BLOCK_ROTARY_SINES_NAME,
    DRAFTER_CONTEXT_ROTARY_COSINES_NAME, DRAFTER_CONTEXT_ROTARY_SINES_NAME,
    DRAFTER_CONTEXT_SLOT_START_NAME, DRAFTER_FULL_CONTEXT_MASK_NAME,
    DRAFTER_PROPOSAL_HIDDEN_OUTPUT_NAME, DRAFTER_SELECTOR_PROJECTED_OUTPUT_NAME,
    DRAFTER_SLIDING_CONTEXT_MASK_NAME, draft_round_function_name, draft_round_interface,
    drafter_ingest_kv_output_name, drafter_kv_state_name, drafter_tap_input_name,
    ingest_context_function_name, ingest_context_interface,
};
use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};

/// Outputs read back from one `draft_round_<W>` ANE execution.
#[derive(Clone, Debug)]
pub struct DrafterRoundOutputs {
    /// Channel-major `[hidden_size, block_size - 1]` fp16 proposal hidden states,
    /// ready to pass directly into `output_head.mlmodelc`'s `draft_<W-1>`.
    pub proposal_hidden_fp16: Vec<u16>,
    /// Row-major `[block_size - 1, selector_rank]` f32 candidate-selector
    /// projections ready for `select_host_linear_chain` (empty when no selector).
    pub selector_projected_f32: Vec<f32>,
}

/// Loaded pure-ANE DFlash2 drafter programs, persistent `MLState`, and
/// reusable host scratch buffers.
pub struct DFlashDrafterRunner {
    shape: DFlashDrafterShape,
    draft_program: CoreMlGraphProgram,
    ingest_program: CoreMlGraphProgram,
    state: CoreMlState,
    write_cursor: usize,
    next_context_position: usize,
    has_context: bool,
    prefix_history: DrafterPrefixHistory,
    tap_names: Vec<String>,
    kv_state_names: Vec<String>,
    ingest_kv_output_names: Vec<String>,
    rotary_cache: RotaryPositionCache,
    tap_scratch_fp16: Vec<u16>,
    ingest_kv_scratch_fp16: Vec<u16>,
    sliding_mask_fp16: Vec<u16>,
    full_mask_fp16: Vec<u16>,
    /// Tracks how many leading KV slots in `sliding_mask_fp16` / `full_mask_fp16`
    /// may contain unmasked (`0.0`) values so unused trailing slots stay
    /// pre-filled with `MASKED_SCORE` without touching the full 4,352-slot array.
    mask_dirty_upper_bound: usize,
    selector_projected_scratch_f32: Vec<f32>,
}

impl DFlashDrafterRunner {
    /// Loads both `draft_round_<W>` and `ingest_context_<C>` from compiled
    /// `drafter.mlmodelc` on `compute_units` and allocates one shared `MLState`.
    pub fn load(
        compiled_model_path: &Path,
        shape: DFlashDrafterShape,
        compute_units: CoreMlComputeUnits,
    ) -> Result<Self, DrafterRunnerError> {
        shape.validate()?;
        let draft_name = draft_round_function_name(shape.block_size);
        let ingest_name = ingest_context_function_name(shape.ingest_context_width);
        let draft_iface = draft_round_interface(&shape)?;
        let ingest_iface = ingest_context_interface(&shape)?;
        let draft_program = CoreMlGraphProgram::load_function(
            compiled_model_path,
            Some(&draft_name),
            draft_iface,
            compute_units,
        )
        .map_err(|err| CoreMlProgramError::Load(format!("{draft_name}: {err}")))?;
        let ingest_program = CoreMlGraphProgram::load_function(
            compiled_model_path,
            Some(&ingest_name),
            ingest_iface,
            compute_units,
        )
        .map_err(|err| CoreMlProgramError::Load(format!("{ingest_name}: {err}")))?;
        let state = CoreMlState::new_for_program(&draft_program)?;
        let tap_names = (0..shape.target_tap_count)
            .map(drafter_tap_input_name)
            .collect();
        let kv_state_names = (0..shape.layer_count())
            .map(drafter_kv_state_name)
            .collect();
        let ingest_kv_output_names = (0..shape.layer_count())
            .map(drafter_ingest_kv_output_name)
            .collect();
        let max_tap_width = shape.ingest_context_width.max(shape.block_size);
        let ingest_kv_len = shape.ingest_context_width * shape.key_value_channels() * 2;
        let selector_projected_len = shape
            .selector_rank
            .unwrap_or(0)
            .saturating_mul(shape.proposal_slot_count());
        let masked_bits = f32_to_f16_bits(MASKED_SCORE);
        let rotary_cache =
            RotaryPositionCache::new(shape.rotary_pair_count(), shape.rope_theta, max_tap_width);
        Ok(Self {
            tap_scratch_fp16: vec![0_u16; shape.hidden_size * max_tap_width],
            ingest_kv_scratch_fp16: vec![0_u16; ingest_kv_len],
            sliding_mask_fp16: vec![masked_bits; shape.kv_slot_count * shape.block_size],
            full_mask_fp16: vec![masked_bits; shape.kv_slot_count],
            mask_dirty_upper_bound: 0,
            selector_projected_scratch_f32: vec![0.0_f32; selector_projected_len],
            rotary_cache,
            shape,
            draft_program,
            ingest_program,
            state,
            write_cursor: 0,
            next_context_position: 0,
            has_context: false,
            prefix_history: DrafterPrefixHistory::new(),
            tap_names,
            kv_state_names,
            ingest_kv_output_names,
        })
    }

    #[must_use]
    pub fn shape(&self) -> &DFlashDrafterShape {
        &self.shape
    }

    #[must_use]
    pub fn draft_program(&self) -> &CoreMlGraphProgram {
        &self.draft_program
    }

    /// Most recent row-major `[block_size - 1, selector_rank]` candidate-selector
    /// projections populated by [`Self::draft_round_zero_copy`].
    #[must_use]
    pub fn selector_projected_f32(&self) -> &[f32] {
        &self.selector_projected_scratch_f32
    }

    #[must_use]
    pub fn draft_program_mut(&mut self) -> &mut CoreMlGraphProgram {
        &mut self.draft_program
    }

    #[must_use]
    pub fn ingest_program_mut(&mut self) -> &mut CoreMlGraphProgram {
        &mut self.ingest_program
    }

    #[must_use]
    pub fn next_context_position(&self) -> usize {
        self.next_context_position
    }

    #[must_use]
    pub fn write_cursor(&self) -> usize {
        self.write_cursor
    }

    /// Resets the drafter KV state for a new request starting at `first_context_position`
    /// without prefix token tracking.
    pub fn reset(&mut self, first_context_position: usize) -> Result<(), DrafterRunnerError> {
        self.clear_kv_state_at(first_context_position)?;
        self.prefix_history.reset_untracked();
        Ok(())
    }

    /// Resets the drafter KV state before ingesting taps starting at
    /// `prefix_tokens.len()`, recording `prefix_tokens` (`[0 .. first_context_position)`)
    /// so subsequent turns can verify and rewind to any matching prefix.
    pub fn reset_with_prefix(&mut self, prefix_tokens: &[u32]) -> Result<(), DrafterRunnerError> {
        self.clear_kv_state_at(prefix_tokens.len())?;
        self.prefix_history.reset_with_prefix(prefix_tokens);
        Ok(())
    }

    /// Rewinds `write_cursor` and `next_context_position` in `O(target_prefix.len())`
    /// (`0` Neural Engine dispatches) when the resident drafter KV buffer already
    /// holds a valid window covering `target_prefix` (`[0 .. target_prefix.len())`).
    pub fn rewind_to_matching_prefix(&mut self, target_prefix: &[u32]) -> bool {
        let Some(rewound_cursor) = self.prefix_history.plan_rewind(
            target_prefix,
            self.write_cursor,
            self.next_context_position,
        ) else {
            return false;
        };
        self.write_cursor = rewound_cursor;
        self.next_context_position = target_prefix.len();
        self.has_context = rewound_cursor > 0;
        self.prefix_history.truncate_to(target_prefix.len());
        self.clear_dirty_masks();
        true
    }

    fn clear_kv_state_at(
        &mut self,
        first_context_position: usize,
    ) -> Result<(), DrafterRunnerError> {
        self.state.zero_all()?;
        self.clear_dirty_masks();
        self.write_cursor = 0;
        self.next_context_position = first_context_position;
        self.has_context = false;
        Ok(())
    }

    /// Bulk-ingests `token_count` channel-major `[hidden_size, token_count]`
    /// target tap slices into `drafter_kv_<L>`.
    pub fn ingest_context_taps(
        &mut self,
        taps_by_layer: &[&[u16]],
        token_count: usize,
    ) -> Result<(), DrafterRunnerError> {
        self.ingest_context_taps_inner(taps_by_layer, token_count, None)
    }

    /// Bulk-ingests `token_ids.len()` channel-major target tap slices while
    /// appending `token_ids` to the resident prefix ledger for future rewinds.
    pub fn ingest_context_taps_with_tokens(
        &mut self,
        taps_by_layer: &[&[u16]],
        token_ids: &[u32],
    ) -> Result<(), DrafterRunnerError> {
        self.ingest_context_taps_inner(taps_by_layer, token_ids.len(), Some(token_ids))
    }

    fn ingest_context_taps_inner(
        &mut self,
        taps_by_layer: &[&[u16]],
        token_count: usize,
        tracked_token_ids: Option<&[u32]>,
    ) -> Result<(), DrafterRunnerError> {
        self.validate_tap_slices(taps_by_layer, token_count)?;
        if token_count == 0 {
            return Ok(());
        }
        let position_before = self.next_context_position;
        let max_keep = self.shape.sliding_window.min(
            self.shape
                .kv_slot_count
                .saturating_sub(self.shape.block_size),
        );
        let skip = token_count.saturating_sub(max_keep);
        if skip > 0 {
            self.clear_kv_state_at(self.next_context_position + skip)?;
        }
        let ingest_width = self.shape.ingest_context_width;
        let mut offset = skip;
        while offset < token_count {
            let chunk_len = (token_count - offset).min(ingest_width);
            self.ingest_one_context_chunk(taps_by_layer, token_count, offset, chunk_len)?;
            offset += chunk_len;
        }
        match tracked_token_ids {
            Some(token_ids) => self
                .prefix_history
                .append_tokens(token_ids, position_before),
            None => self.prefix_history.note_untracked_advance(token_count),
        }
        Ok(())
    }

    fn ingest_one_context_chunk(
        &mut self,
        taps_by_layer: &[&[u16]],
        token_count: usize,
        offset: usize,
        chunk_len: usize,
    ) -> Result<(), DrafterRunnerError> {
        let ingest_width = self.shape.ingest_context_width;
        self.compact_kv_if_needed(chunk_len)?;
        self.write_padded_tap_inputs(
            true,
            taps_by_layer,
            token_count,
            offset,
            chunk_len,
            ingest_width,
        )?;
        let (cosines_fp16, sines_fp16) = self
            .rotary_cache
            .tables_fp16(self.next_context_position, ingest_width);
        self.ingest_program
            .write_input(DRAFTER_CONTEXT_ROTARY_COSINES_NAME, cosines_fp16)?;
        self.ingest_program
            .write_input(DRAFTER_CONTEXT_ROTARY_SINES_NAME, sines_fp16)?;
        self.ingest_program.predict()?;
        let valid_elements = chunk_len * self.shape.key_value_channels() * 2;
        for layer_index in 0..self.shape.layer_count() {
            self.ingest_program.read_output(
                &self.ingest_kv_output_names[layer_index],
                &mut self.ingest_kv_scratch_fp16,
            )?;
            self.state.write_fp16_rows(
                &self.kv_state_names[layer_index],
                self.write_cursor,
                chunk_len,
                &self.ingest_kv_scratch_fp16[..valid_elements],
            )?;
        }
        self.write_cursor += chunk_len;
        self.next_context_position += chunk_len;
        self.has_context = true;
        Ok(())
    }

    /// Runs one `draft_round_<W>` pass and copies out `proposal_hidden` +
    /// row-major `selector_projected`.
    pub fn draft_round(
        &mut self,
        new_taps_by_layer: &[&[u16]],
        new_context_count: usize,
        block_embeddings_fp16: &[u16],
    ) -> Result<DrafterRoundOutputs, DrafterRunnerError> {
        self.execute_draft_round_kernel(
            new_taps_by_layer,
            new_context_count,
            block_embeddings_fp16,
        )?;
        self.prefix_history
            .note_untracked_advance(new_context_count);
        let proposal_slots = self.shape.proposal_slot_count();
        let mut proposal_hidden_fp16 = vec![0_u16; self.shape.hidden_size * proposal_slots];
        self.draft_program.read_output(
            DRAFTER_PROPOSAL_HIDDEN_OUTPUT_NAME,
            &mut proposal_hidden_fp16,
        )?;
        self.populate_selector_projected_scratch()?;
        Ok(DrafterRoundOutputs {
            proposal_hidden_fp16,
            selector_projected_f32: self.selector_projected_scratch_f32.clone(),
        })
    }

    /// Zero-copy `draft_round_<W>` pass keeping `proposal_hidden` on its IOSurface.
    pub fn draft_round_zero_copy(
        &mut self,
        new_taps_by_layer: &[&[u16]],
        new_context_count: usize,
        block_embeddings_fp16: &[u16],
    ) -> Result<&[f32], DrafterRunnerError> {
        self.execute_draft_round_kernel(
            new_taps_by_layer,
            new_context_count,
            block_embeddings_fp16,
        )?;
        self.prefix_history
            .note_untracked_advance(new_context_count);
        self.populate_selector_projected_scratch()?;
        Ok(&self.selector_projected_scratch_f32)
    }

    /// Tracked variant of [`Self::draft_round_zero_copy`] that records
    /// `new_context_token_ids` (`0..=W`) into the resident prefix ledger.
    pub fn draft_round_zero_copy_with_tokens(
        &mut self,
        new_taps_by_layer: &[&[u16]],
        new_context_token_ids: &[u32],
        block_embeddings_fp16: &[u16],
    ) -> Result<&[f32], DrafterRunnerError> {
        let position_before = self.next_context_position;
        self.execute_draft_round_kernel(
            new_taps_by_layer,
            new_context_token_ids.len(),
            block_embeddings_fp16,
        )?;
        self.prefix_history
            .append_tokens(new_context_token_ids, position_before);
        self.populate_selector_projected_scratch()?;
        Ok(&self.selector_projected_scratch_f32)
    }

    fn execute_draft_round_kernel(
        &mut self,
        new_taps_by_layer: &[&[u16]],
        new_context_count: usize,
        block_embeddings_fp16: &[u16],
    ) -> Result<(), DrafterRunnerError> {
        let block_size = self.shape.block_size;
        if new_context_count > block_size {
            return Err(DrafterRunnerError::InvalidInput(
                "new_context_count exceeds drafter block_size",
            ));
        }
        if block_embeddings_fp16.len() != self.shape.hidden_size * block_size {
            return Err(DrafterRunnerError::InvalidInput(
                "block_embeddings_fp16 length does not match hidden_size * block_size",
            ));
        }
        if new_context_count > 0 {
            self.validate_tap_slices(new_taps_by_layer, new_context_count)?;
        }
        self.compact_kv_if_needed(block_size)?;

        self.write_padded_tap_inputs(
            false,
            new_taps_by_layer,
            new_context_count,
            0,
            new_context_count,
            block_size,
        )?;
        self.draft_program
            .write_input(DRAFTER_BLOCK_EMBEDDINGS_NAME, block_embeddings_fp16)?;

        let ctx_pos = self.next_context_position;
        let block_pos = ctx_pos + new_context_count;
        self.write_round_rotary_inputs(ctx_pos, block_pos)?;
        self.draft_program
            .write_int32_input(DRAFTER_CONTEXT_SLOT_START_NAME, &[self.write_cursor as i32])?;

        let valid_after = self.write_cursor + new_context_count;
        self.write_context_masks(valid_after)?;
        self.draft_program.predict_with_state(&mut self.state)?;

        self.write_cursor = valid_after;
        self.next_context_position = block_pos;
        if new_context_count > 0 {
            self.has_context = true;
        }
        Ok(())
    }

    fn write_round_rotary_inputs(
        &mut self,
        ctx_pos: usize,
        block_pos: usize,
    ) -> Result<(), DrafterRunnerError> {
        let block_size = self.shape.block_size;
        let (ctx_cos, ctx_sin) = self.rotary_cache.tables_fp16(ctx_pos, block_size);
        self.draft_program
            .write_input(DRAFTER_CONTEXT_ROTARY_COSINES_NAME, ctx_cos)?;
        self.draft_program
            .write_input(DRAFTER_CONTEXT_ROTARY_SINES_NAME, ctx_sin)?;
        let (blk_cos, blk_sin) = self.rotary_cache.tables_fp16(block_pos, block_size);
        self.draft_program
            .write_input(DRAFTER_BLOCK_ROTARY_COSINES_NAME, blk_cos)?;
        self.draft_program
            .write_input(DRAFTER_BLOCK_ROTARY_SINES_NAME, blk_sin)?;
        Ok(())
    }

    fn clear_dirty_masks(&mut self) {
        reset_dirty_context_masks(
            &self.shape,
            &mut self.sliding_mask_fp16,
            &mut self.full_mask_fp16,
            &mut self.mask_dirty_upper_bound,
            f32_to_f16_bits(MASKED_SCORE),
        );
    }

    fn write_context_masks(
        &mut self,
        valid_context_slots: usize,
    ) -> Result<(), DrafterRunnerError> {
        let masked_bits = f32_to_f16_bits(MASKED_SCORE);
        let zero_bits = f32_to_f16_bits(0.0);
        if valid_context_slots < self.mask_dirty_upper_bound {
            self.clear_dirty_masks();
        }
        if self.shape.has_sliding_attention_layer() {
            populate_sliding_window_mask(
                &mut self.sliding_mask_fp16,
                valid_context_slots,
                self.shape.block_size,
                self.shape.sliding_window,
                masked_bits,
                zero_bits,
            );
            self.draft_program
                .write_input(DRAFTER_SLIDING_CONTEXT_MASK_NAME, &self.sliding_mask_fp16)?;
        }
        if self.shape.has_full_attention_layer() {
            let prev_dirty = self.mask_dirty_upper_bound.min(valid_context_slots);
            if prev_dirty < valid_context_slots {
                self.full_mask_fp16[prev_dirty..valid_context_slots].fill(zero_bits);
            }
            self.draft_program
                .write_input(DRAFTER_FULL_CONTEXT_MASK_NAME, &self.full_mask_fp16)?;
        }
        self.mask_dirty_upper_bound = self.mask_dirty_upper_bound.max(valid_context_slots);
        Ok(())
    }

    fn populate_selector_projected_scratch(&mut self) -> Result<(), DrafterRunnerError> {
        let Some(rank) = self.shape.selector_rank else {
            return Ok(());
        };
        let proposal_slots = self.shape.proposal_slot_count();
        let locked = self
            .draft_program
            .lock_output_surface(DRAFTER_SELECTOR_PROJECTED_OUTPUT_NAME)?;
        for rank_index in 0..rank {
            let row = locked.fp16_row(rank_index);
            for slot in 0..proposal_slots {
                self.selector_projected_scratch_f32[slot * rank + rank_index] =
                    f16_bits_to_f32(row[slot]);
            }
        }
        Ok(())
    }

    fn compact_kv_if_needed(
        &mut self,
        incoming_write_width: usize,
    ) -> Result<(), DrafterRunnerError> {
        if self.write_cursor + incoming_write_width <= self.shape.kv_slot_count {
            return Ok(());
        }
        let max_keep = self.shape.sliding_window.saturating_sub(1).min(
            self.shape
                .kv_slot_count
                .saturating_sub(incoming_write_width),
        );
        let keep = max_keep.min(self.write_cursor);
        if keep > 0 {
            let source_offset = self.write_cursor - keep;
            for state_name in &self.kv_state_names {
                self.state
                    .copy_rows_within(state_name, source_offset, state_name, 0, keep)?;
            }
        }
        self.clear_dirty_masks();
        self.write_cursor = keep;
        Ok(())
    }

    fn validate_tap_slices(
        &self,
        taps_by_layer: &[&[u16]],
        token_count: usize,
    ) -> Result<(), DrafterRunnerError> {
        validate_tap_slice_dimensions(
            taps_by_layer,
            self.shape.target_tap_count,
            self.shape.hidden_size,
            token_count,
        )
    }

    fn write_padded_tap_inputs(
        &mut self,
        is_ingest: bool,
        taps_by_layer: &[&[u16]],
        source_stride: usize,
        source_offset: usize,
        valid_len: usize,
        target_width: usize,
    ) -> Result<(), DrafterRunnerError> {
        let hidden = self.shape.hidden_size;
        let scratch = &mut self.tap_scratch_fp16[..hidden * target_width];
        let program = if is_ingest {
            &mut self.ingest_program
        } else {
            &mut self.draft_program
        };
        for (tap_index, tap_name) in self.tap_names.iter().enumerate() {
            if valid_len == 0 {
                scratch.fill(0);
                program.write_input(tap_name, scratch)?;
                continue;
            }
            if valid_len == target_width && source_offset == 0 && source_stride == target_width {
                program.write_input(tap_name, taps_by_layer[tap_index])?;
                continue;
            }
            copy_padded_channel_major_tap_slice(
                taps_by_layer[tap_index],
                hidden,
                source_stride,
                source_offset,
                valid_len,
                target_width,
                scratch,
            );
            program.write_input(tap_name, scratch)?;
        }
        Ok(())
    }
}

/// Errors produced by [`DFlashDrafterRunner`].
#[derive(Debug, thiserror::Error)]
pub enum DrafterRunnerError {
    #[error("invalid drafter runner input: {0}")]
    InvalidInput(&'static str),
    #[error(transparent)]
    Document(#[from] DFlashDrafterError),
    #[error(transparent)]
    CoreMl(#[from] CoreMlProgramError),
}
