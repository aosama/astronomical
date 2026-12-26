//! Exact token-sequence history tracker for zero-cost in-memory DFlash2
//! drafter KV prefix reuse and rewind across multi-turn conversations and
//! `astro_ssd_prompt_cache` restores (issue #3551).
//!
//! Because `DFlashDrafterRunner` compacts its `MLState` KV ring buffer once
//! `write_cursor + incoming_width > kv_slot_count`, KV slot `0` can start at a
//! non-zero sequence offset `first_slot_position = next_context_position - write_cursor`.
//! Recording the full committed token sequence `[0 .. next_context_position)`
//! (`32 KiB` at `8,192` tokens, `512 KiB` at `131,072` tokens) verifies prefix
//! identity from token `0` while computing the exact rewound `write_cursor`
//! inside the compacted KV ring buffer in `O(prefix_len)` integer comparisons.

/// Tracks the committed token sequence `[0 .. next_context_position)` backing
/// the currently resident KV rows in `DFlashDrafterRunner`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DrafterPrefixHistory {
    token_ids: Vec<u32>,
    is_valid: bool,
}

impl DrafterPrefixHistory {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Clears token tracking when a caller resets the drafter to an arbitrary
    /// sequence offset without supplying the preceding prompt token IDs.
    pub(crate) fn reset_untracked(&mut self) {
        self.token_ids.clear();
        self.is_valid = false;
    }

    /// Initializes history to `prefix_tokens` (`[0 .. prefix_tokens.len())`)
    /// when resetting the drafter right before ingesting a prompt tail.
    pub(crate) fn reset_with_prefix(&mut self, prefix_tokens: &[u32]) {
        self.token_ids.clear();
        self.token_ids.extend_from_slice(prefix_tokens);
        self.is_valid = true;
    }

    /// Appends `appended_tokens` committed starting at `expected_position_before`.
    /// Invalidates tracking if an untracked step previously desynchronized positions.
    pub(crate) fn append_tokens(
        &mut self,
        appended_tokens: &[u32],
        expected_position_before: usize,
    ) {
        if !self.is_valid || self.token_ids.len() != expected_position_before {
            self.reset_untracked();
            return;
        }
        self.token_ids.extend_from_slice(appended_tokens);
    }

    /// Invalidates token tracking when a caller advances drafter KV positions
    /// via an untracked API that does not supply token IDs.
    pub(crate) fn note_untracked_advance(&mut self, advanced_token_count: usize) {
        if advanced_token_count > 0 {
            self.reset_untracked();
        }
    }

    /// Computes the rewound `write_cursor` (`1 ..= write_cursor`) when the
    /// resident drafter KV buffer already holds a valid suffix covering
    /// `target_prefix` (`[0 .. target_prefix.len())`).
    #[must_use]
    pub(crate) fn plan_rewind(
        &self,
        target_prefix: &[u32],
        write_cursor: usize,
        next_context_position: usize,
    ) -> Option<usize> {
        if !self.is_valid || write_cursor == 0 || self.token_ids.len() != next_context_position {
            return None;
        }
        let target_len = target_prefix.len();
        let first_slot_position = next_context_position.saturating_sub(write_cursor);
        if target_len <= first_slot_position || target_len > next_context_position {
            return None;
        }
        if self.token_ids[..target_len] != *target_prefix {
            return None;
        }
        Some(target_len - first_slot_position)
    }

    /// Truncates the recorded history after rewinding `next_context_position`
    /// to `rewound_position`.
    pub(crate) fn truncate_to(&mut self, rewound_position: usize) {
        if self.is_valid && rewound_position <= self.token_ids.len() {
            self.token_ids.truncate(rewound_position);
        } else {
            self.reset_untracked();
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn tracked_tokens(&self) -> Option<&[u32]> {
        self.is_valid.then_some(self.token_ids.as_slice())
    }
}

/// Resets previously unmasked leading KV slots (`0 .. dirty_upper_bound`) back
/// to `masked_bits` (`-10,000` in fp16) without touching untouched trailing slots.
pub(crate) fn reset_dirty_context_masks(
    shape: &crate::documents::dflash_drafter::DFlashDrafterShape,
    sliding_mask_fp16: &mut [u16],
    full_mask_fp16: &mut [u16],
    mask_dirty_upper_bound: &mut usize,
    masked_bits: u16,
) {
    if *mask_dirty_upper_bound == 0 {
        return;
    }
    let dirty_slots = (*mask_dirty_upper_bound).min(shape.kv_slot_count);
    if shape.has_sliding_attention_layer() {
        sliding_mask_fp16[..dirty_slots * shape.block_size].fill(masked_bits);
    }
    if shape.has_full_attention_layer() {
        full_mask_fp16[..dirty_slots].fill(masked_bits);
    }
    *mask_dirty_upper_bound = 0;
}

/// Populates the `[kv_slot_count, block_size]` sliding-window mask for
/// `0 .. valid_context_slots`, leaving trailing slots pre-filled with `masked_bits`.
pub(crate) fn populate_sliding_window_mask(
    sliding_mask_fp16: &mut [u16],
    valid_context_slots: usize,
    block_size: usize,
    sliding_window: usize,
    masked_bits: u16,
    zero_bits: u16,
) {
    let fully_masked_end =
        (valid_context_slots + block_size.saturating_sub(1)).saturating_sub(sliding_window);
    let boundary_start = valid_context_slots.saturating_sub(sliding_window);
    let fully_masked_clamped = boundary_start.min(valid_context_slots);
    if fully_masked_clamped > 0 {
        sliding_mask_fp16[..fully_masked_clamped * block_size].fill(masked_bits);
    }
    let transition_end = fully_masked_end.min(valid_context_slots);
    for slot_index in fully_masked_clamped..transition_end {
        let row = &mut sliding_mask_fp16[slot_index * block_size..(slot_index + 1) * block_size];
        for (block_offset, cell) in row.iter_mut().enumerate() {
            let is_visible = valid_context_slots + block_offset < slot_index + sliding_window;
            *cell = if is_visible { zero_bits } else { masked_bits };
        }
    }
    if transition_end < valid_context_slots {
        sliding_mask_fp16[transition_end * block_size..valid_context_slots * block_size]
            .fill(zero_bits);
    }
}

/// Copies `[hidden_size, valid_len]` from `source` (strided by `source_stride`
/// at column `source_offset`) into `[hidden_size, target_width]` `scratch`,
/// zero-padding any trailing columns `valid_len .. target_width`.
pub(crate) fn copy_padded_channel_major_tap_slice(
    source: &[u16],
    hidden_size: usize,
    source_stride: usize,
    source_offset: usize,
    valid_len: usize,
    target_width: usize,
    scratch: &mut [u16],
) {
    if valid_len == 0 {
        scratch.fill(0);
        return;
    }
    for channel_index in 0..hidden_size {
        let src_start = channel_index * source_stride + source_offset;
        let dst_start = channel_index * target_width;
        scratch[dst_start..dst_start + valid_len]
            .copy_from_slice(&source[src_start..src_start + valid_len]);
        if valid_len < target_width {
            scratch[dst_start + valid_len..dst_start + target_width].fill(0);
        }
    }
}

/// Checks that `taps_by_layer` holds `expected_tap_count` slices each of length
/// `hidden_size * token_count`.
pub(crate) fn validate_tap_slice_dimensions(
    taps_by_layer: &[&[u16]],
    expected_tap_count: usize,
    hidden_size: usize,
    token_count: usize,
) -> Result<(), super::dflash_drafter_runner::DrafterRunnerError> {
    if taps_by_layer.len() != expected_tap_count {
        return Err(
            super::dflash_drafter_runner::DrafterRunnerError::InvalidInput(
                "tap slice count does not match target_tap_count",
            ),
        );
    }
    let expected_elements = hidden_size * token_count;
    for tap_slice in taps_by_layer {
        if tap_slice.len() != expected_elements {
            return Err(
                super::dflash_drafter_runner::DrafterRunnerError::InvalidInput(
                    "tap slice length does not match hidden_size * token_count",
                ),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_plan_exact_rewind_across_compacted_and_uncompacted_kv_windows() {
        let mut history = DrafterPrefixHistory::new();
        // Simulate a 6-token prompt where only the trailing 4 tokens were ingested into KV:
        // prefix before taps = [10, 11], ingested taps = [12, 13, 14, 15], generated = [16, 17].
        history.reset_with_prefix(&[10, 11]);
        history.append_tokens(&[12, 13, 14, 15], 2);
        history.append_tokens(&[16, 17], 6);
        assert_eq!(
            history.tracked_tokens(),
            Some(&[10, 11, 12, 13, 14, 15, 16, 17][..])
        );

        // Positive: compacted window holds 6 KV slots covering positions [2..8).
        // Rewinding to restored prefix [10, 11, 12, 13, 14] (len 5) keeps 5 - 2 = 3 KV slots.
        let rewound_cursor = history.plan_rewind(&[10, 11, 12, 13, 14], 6, 8);
        assert_eq!(rewound_cursor, Some(3));

        // Edge/boundary: rewinding to the exact current end (len 8) keeps all 6 KV slots.
        assert_eq!(
            history.plan_rewind(&[10, 11, 12, 13, 14, 15, 16, 17], 6, 8),
            Some(6)
        );

        // Edge/boundary: rewinding to `first_slot_position` (len 2 -> 0 retained KV slots)
        // returns None so the caller performs a clean reset instead of claiming warm context.
        assert_eq!(history.plan_rewind(&[10, 11], 6, 8), None);

        // Negative: diverged early prefix token [10, 99, 12, 13, 14] is rejected even though
        // the compacted KV tail [12, 13, 14] matches.
        assert_eq!(history.plan_rewind(&[10, 99, 12, 13, 14], 6, 8), None);

        history.truncate_to(5);
        assert_eq!(history.tracked_tokens(), Some(&[10, 11, 12, 13, 14][..]));
    }

    #[test]
    fn should_reject_rewind_after_untracked_advance_or_desynchronized_position() {
        let mut history = DrafterPrefixHistory::new();
        history.reset_with_prefix(&[1, 2, 3]);
        // Zero-token untracked advance preserves validity.
        history.note_untracked_advance(0);
        assert_eq!(history.plan_rewind(&[1, 2], 3, 3), Some(2));

        // Non-zero untracked advance invalidates history.
        history.note_untracked_advance(1);
        assert_eq!(history.tracked_tokens(), None);
        assert_eq!(history.plan_rewind(&[1, 2], 3, 4), None);

        // Desynchronized append position also invalidates history safely.
        history.reset_with_prefix(&[1, 2, 3]);
        history.append_tokens(&[4], 99);
        assert_eq!(history.tracked_tokens(), None);
    }
}
