//! Snapshot and restore operations for [`StatefulDecoderStack`], enabling
//! `astro_ssd_prompt_cache` persistence across single-bank and multi-bank
//! long-context tiers without duplicating `MLState` internals into callers.

use super::run_error::DecoderRunError;
use super::stateful_chunk_wiring::invalidate_all_bucket_mask_syncs;
use super::stateful_decoder_stack::StatefulDecoderStack;
use crate::documents::decoder_layer::causal_attention::MASKED_SCORE;
use crate::documents::decoder_layer::feature_names::layer_feature_name;
use crate::documents::decoder_layer::stateful_decoder::{
    KEY_VALUE_STATE_PREFIX, archive_kv_bank_location,
};
use crate::weights::half_precision::f32_to_f16_bits;

/// One contiguous bank-local slice mapped from an absolute token range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BankedKvRowSegment {
    pub state_name: String,
    pub row_offset: usize,
    pub row_count: usize,
}

/// Maps `[token_start, token_end)` into ordered `(state_name, row_offset, row_count)`
/// segments across frozen archive banks (`0..filled_archive_banks`) and the
/// active bank (`filled_archive_banks`).
pub(crate) fn plan_banked_kv_row_segments(
    local_layer_index: usize,
    token_start: usize,
    token_end: usize,
    filled_archive_banks: usize,
    state_archive_capacity: usize,
    bank_slots: usize,
) -> Result<Vec<BankedKvRowSegment>, DecoderRunError> {
    if token_start >= token_end || bank_slots == 0 {
        return Err(DecoderRunError::InvalidStateSpan {
            reason: "KV token span must be non-empty with positive bank_slots",
        });
    }
    if filled_archive_banks > state_archive_capacity {
        return Err(DecoderRunError::InvalidStateSpan {
            reason: "filled archive banks exceed active MLState archive capacity",
        });
    }
    let mut segments = Vec::new();
    let mut token_cursor = token_start;
    while token_cursor < token_end {
        let bank_index = token_cursor / bank_slots;
        let slot_in_bank = token_cursor % bank_slots;
        let remaining_in_bank = bank_slots - slot_in_bank;
        let segment_rows = remaining_in_bank.min(token_end - token_cursor);
        let (state_name, bank_base_row_offset) = resolve_banked_kv_segment_target(
            local_layer_index,
            bank_index,
            filled_archive_banks,
            state_archive_capacity,
            bank_slots,
        )?;
        segments.push(BankedKvRowSegment {
            state_name,
            row_offset: bank_base_row_offset + slot_in_bank,
            row_count: segment_rows,
        });
        token_cursor += segment_rows;
    }
    Ok(segments)
}

fn resolve_banked_kv_segment_target(
    local_layer_index: usize,
    bank_index: usize,
    filled_archive_banks: usize,
    state_archive_capacity: usize,
    bank_slots: usize,
) -> Result<(String, usize), DecoderRunError> {
    if bank_index < filled_archive_banks {
        if bank_index >= state_archive_capacity {
            return Err(DecoderRunError::InvalidStateSpan {
                reason: "archive bank index exceeds active MLState archive capacity",
            });
        }
        return Ok(archive_kv_bank_location(
            local_layer_index,
            bank_index,
            state_archive_capacity,
            bank_slots,
        ));
    }
    if bank_index == filled_archive_banks {
        return Ok((
            layer_feature_name(KEY_VALUE_STATE_PREFIX, local_layer_index),
            0,
        ));
    }
    Err(DecoderRunError::InvalidStateSpan {
        reason: "KV token span reaches beyond active KV bank",
    })
}

impl StatefulDecoderStack {
    /// Plans every `(tier_slots, token_count)` bucket needed to prefill from
    /// `start_position` through ascending `stop_positions` plus the final
    /// single-token decode bucket, skipping lower tiers already restored.
    #[must_use]
    pub fn required_buckets_for_prompt_stops(
        &self,
        start_position: usize,
        stop_positions: &[usize],
    ) -> Vec<(usize, usize)> {
        self.tier_layout.required_buckets_for_prompt_stops(
            &self.widths_descending,
            start_position,
            stop_positions,
        )
    }

    /// Returns `(channel_count, width)` of a declared `MLState` buffer in `chunk_index`.
    pub fn state_dimensions(
        &self,
        chunk_index: usize,
        state_name: &str,
    ) -> Result<(usize, usize), DecoderRunError> {
        let chunk = self.chunk_at(chunk_index)?;
        let spec = chunk.state.state_spec(state_name)?;
        Ok((spec.channel_count(), spec.width()))
    }

    /// Returns the packed per-token fp16 width (`2 * kv_channels`) of one
    /// attention layer's KV state buffer in `chunk_index`.
    pub fn attention_kv_width(
        &self,
        chunk_index: usize,
        local_layer_index: usize,
    ) -> Result<usize, DecoderRunError> {
        let active_name = layer_feature_name(KEY_VALUE_STATE_PREFIX, local_layer_index);
        let (_, kv_width) = self.state_dimensions(chunk_index, &active_name)?;
        Ok(kv_width)
    }

    /// Reads an entire named fp16 state buffer (e.g. `conv_state_<L>` or
    /// `rec_state_<L>`) from `chunk_index` in channel-major order.
    pub fn read_named_state_fp16(
        &self,
        chunk_index: usize,
        state_name: &str,
    ) -> Result<Vec<u16>, DecoderRunError> {
        let chunk = self.chunk_at(chunk_index)?;
        let spec = chunk.state.state_spec(state_name)?;
        let mut state_fp16_values = vec![0_u16; spec.element_count()];
        chunk.state.read_fp16(state_name, &mut state_fp16_values)?;
        Ok(state_fp16_values)
    }

    /// Writes an entire named fp16 state buffer into `chunk_index`.
    pub fn write_named_state_fp16(
        &mut self,
        chunk_index: usize,
        state_name: &str,
        fp16_values: &[u16],
    ) -> Result<(), DecoderRunError> {
        let chunk = self.chunk_mut_at(chunk_index)?;
        let expected = chunk.state.state_spec(state_name)?.element_count();
        if fp16_values.len() != expected {
            return Err(DecoderRunError::StateElementCountMismatch {
                expected,
                actual: fp16_values.len(),
            });
        }
        chunk.state.write_fp16(state_name, fp16_values)?;
        Ok(())
    }

    /// Extracts packed slot-major KV rows for `[token_start, token_end)` of one
    /// attention layer, seamlessly reading across frozen archive banks and the
    /// active bank.
    pub fn read_attention_kv_span(
        &self,
        chunk_index: usize,
        local_layer_index: usize,
        token_start: usize,
        token_end: usize,
    ) -> Result<Vec<u16>, DecoderRunError> {
        if token_end > self.position {
            return Err(DecoderRunError::InvalidStateSpan {
                reason: "KV snapshot span exceeds current decoder position",
            });
        }
        let (kv_width, segments) =
            self.plan_layer_kv_segments(chunk_index, local_layer_index, token_start, token_end)?;
        let chunk = self.chunk_at(chunk_index)?;
        let total_elements = (token_end - token_start) * kv_width;
        let mut output_fp16 = vec![0_u16; total_elements];
        let mut output_offset = 0_usize;
        for segment in segments {
            let segment_elements = segment.row_count * kv_width;
            chunk.state.read_fp16_rows(
                &segment.state_name,
                segment.row_offset,
                segment.row_count,
                &mut output_fp16[output_offset..output_offset + segment_elements],
            )?;
            output_offset += segment_elements;
        }
        Ok(output_fp16)
    }

    /// Prepares every chunk's `MLState`, position counters, and attention masks
    /// to receive `restored_token_count` tokens of restored prefix state ahead
    /// of continuing up to `target_context_tokens`.
    ///
    /// Callers must populate all restored KV spans and DeltaNet boundary states
    /// before resuming prefill, or call [`Self::restart`] on restore failure so
    /// partial state is never observed.
    pub fn begin_state_restore(
        &mut self,
        restored_token_count: usize,
        target_context_tokens: usize,
    ) -> Result<(), DecoderRunError> {
        let max_slots = self.tier_layout.max_context_slots();
        if restored_token_count > max_slots || target_context_tokens < restored_token_count {
            return Err(DecoderRunError::InvalidStateSpan {
                reason: "restored token count exceeds target or maximum context capacity",
            });
        }
        let (filled_archives, active_slot) = self
            .tier_layout
            .position_to_bank_coordinates(restored_token_count);
        // Ensure `MLState` declares enough archive banks for both the restored
        // prefix's already-rolled banks and the upcoming target context tier.
        let desired_tier = self
            .tier_layout
            .tier_for_token_count(target_context_tokens)
            .max(self.tier_layout.tier_for_filled_archives(filled_archives));
        self.reset_state_for_tier(desired_tier)?;
        self.position = restored_token_count;
        self.filled_archive_banks = filled_archives;
        self.active_slot = active_slot;
        let masked_bits = f32_to_f16_bits(MASKED_SCORE);
        self.context_mask_fp16.fill(masked_bits);
        self.context_mask_fp16[..active_slot].fill(0);
        self.archive_bank_mask_fp16.fill(masked_bits);
        self.archive_bank_mask_fp16[..filled_archives].fill(0);
        invalidate_all_bucket_mask_syncs(&mut self.chunks);
        Ok(())
    }

    /// Writes packed slot-major KV rows for `[token_start, token_start + token_count)`
    /// directly into the archive and/or active bank slots configured by
    /// [`Self::begin_state_restore`].
    pub fn write_restored_attention_kv_span(
        &mut self,
        chunk_index: usize,
        local_layer_index: usize,
        token_start: usize,
        token_count: usize,
        fp16_values: &[u16],
    ) -> Result<(), DecoderRunError> {
        let Some(token_end) = token_start.checked_add(token_count) else {
            return Err(DecoderRunError::InvalidStateSpan {
                reason: "KV restore token span overflowed",
            });
        };
        if token_count == 0 || token_end > self.position {
            return Err(DecoderRunError::InvalidStateSpan {
                reason: "KV restore span must lie inside restored decoder position",
            });
        }
        let (kv_width, segments) =
            self.plan_layer_kv_segments(chunk_index, local_layer_index, token_start, token_end)?;
        let expected_elements = token_count * kv_width;
        if fp16_values.len() != expected_elements {
            return Err(DecoderRunError::StateElementCountMismatch {
                expected: expected_elements,
                actual: fp16_values.len(),
            });
        }
        let chunk = self.chunk_mut_at(chunk_index)?;
        let mut input_offset = 0_usize;
        for segment in segments {
            let segment_elements = segment.row_count * kv_width;
            chunk.state.write_fp16_rows(
                &segment.state_name,
                segment.row_offset,
                segment.row_count,
                &fp16_values[input_offset..input_offset + segment_elements],
            )?;
            input_offset += segment_elements;
        }
        Ok(())
    }

    fn plan_layer_kv_segments(
        &self,
        chunk_index: usize,
        local_layer_index: usize,
        token_start: usize,
        token_end: usize,
    ) -> Result<(usize, Vec<BankedKvRowSegment>), DecoderRunError> {
        let kv_width = self.attention_kv_width(chunk_index, local_layer_index)?;
        let state_tier_slots = self.chunk_at(chunk_index)?.state_tier_slots;
        let state_archive_capacity = self.tier_layout.archive_banks_for_tier(state_tier_slots);
        let segments = plan_banked_kv_row_segments(
            local_layer_index,
            token_start,
            token_end,
            self.filled_archive_banks,
            state_archive_capacity,
            self.tier_layout.bank_slots(),
        )?;
        Ok((kv_width, segments))
    }

    fn reset_state_for_tier(&mut self, desired_tier: usize) -> Result<(), DecoderRunError> {
        if self.chunks[0].state_tier_slots == desired_tier {
            return self.restart();
        }
        self.allocate_fresh_state_for_tier(desired_tier)
    }

    fn chunk_at(
        &self,
        chunk_index: usize,
    ) -> Result<&super::stateful_chunk_wiring::StatefulChunk, DecoderRunError> {
        self.chunks
            .get(chunk_index)
            .ok_or(DecoderRunError::ChunkIndexOutOfBounds {
                chunk_index,
                chunk_count: self.chunks.len(),
            })
    }

    fn chunk_mut_at(
        &mut self,
        chunk_index: usize,
    ) -> Result<&mut super::stateful_chunk_wiring::StatefulChunk, DecoderRunError> {
        let chunk_count = self.chunks.len();
        self.chunks
            .get_mut(chunk_index)
            .ok_or(DecoderRunError::ChunkIndexOutOfBounds {
                chunk_index,
                chunk_count,
            })
    }
}

#[cfg(test)]
#[path = "stateful_decoder_snapshot_tests.rs"]
mod tests;
