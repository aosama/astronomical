//! Sliding-window channel-major target-tap and token-ID buffer for pure-ANE
//! DFlash2 speculative decoding (issue #3551).
//!
//! Pairs buffered `[hidden_channels, width]` fp16 target taps with their exact
//! committed token IDs and any skipped pre-window prompt prefix so
//! `DFlashDrafterRunner` maintains an exact `[0 .. next_context_position)`
//! token ledger across multi-turn conversations and `astro_ssd_prompt_cache`
//! restores.

/// Channel-major target taps (`[tap_index][hidden_channels * token_count]`) and
/// aligned committed token IDs waiting to enter `DFlashDrafterRunner`.
pub(crate) struct PendingTapBuffer {
    hidden_channels: usize,
    sliding_window: usize,
    tap_count: usize,
    taps_by_layer: Vec<Vec<u16>>,
    token_ids: Vec<u32>,
    first_position: usize,
    /// Prompt tokens `[0 .. first_position)` preceding a cold prompt's sliding
    /// window so `DFlashDrafterRunner::reset_with_prefix` records full prefix
    /// history from token `0` even when early prompt chunks skipped tap capture.
    prefix_before_first_position: Option<Vec<u32>>,
}

impl PendingTapBuffer {
    #[must_use]
    pub(crate) fn new(hidden_channels: usize, sliding_window: usize, tap_count: usize) -> Self {
        Self {
            hidden_channels,
            sliding_window,
            tap_count,
            taps_by_layer: vec![Vec::new(); tap_count],
            token_ids: Vec::new(),
            first_position: 0,
            prefix_before_first_position: None,
        }
    }

    #[must_use]
    pub(crate) const fn tap_count(&self) -> usize {
        self.tap_count
    }

    #[must_use]
    pub(crate) fn pending_token_count(&self) -> usize {
        self.token_ids.len()
    }

    #[must_use]
    pub(crate) const fn first_pending_position(&self) -> usize {
        self.first_position
    }

    #[must_use]
    pub(crate) fn pending_token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    #[must_use]
    pub(crate) fn pending_taps(&self) -> &[Vec<u16>] {
        &self.taps_by_layer
    }

    #[must_use]
    pub(crate) fn prefix_before_first_position(&self) -> Option<&[u32]> {
        self.prefix_before_first_position.as_deref()
    }

    /// Takes ownership of the buffered taps and token IDs for direct passage
    /// into `draft_round_<W>`, advancing `first_position` across the consumed span.
    pub(crate) fn take_for_direct_round(&mut self) -> (Vec<Vec<u16>>, Vec<u32>) {
        let consumed_len = self.token_ids.len();
        let taps = std::mem::replace(&mut self.taps_by_layer, vec![Vec::new(); self.tap_count]);
        let tokens = std::mem::take(&mut self.token_ids);
        self.first_position += consumed_len;
        self.prefix_before_first_position = None;
        (taps, tokens)
    }

    /// Clears the buffered taps and tokens after bulk `ingest_context_64`,
    /// advancing `first_position` to the end of the ingested span.
    pub(crate) fn clear_after_bulk_ingest(&mut self) {
        let consumed_len = self.token_ids.len();
        self.first_position += consumed_len;
        self.token_ids.clear();
        self.prefix_before_first_position = None;
        for tap_buffer in &mut self.taps_by_layer {
            tap_buffer.clear();
        }
    }

    /// Replaces the buffer with the `committed_tokens` (`1..=W`) verified in
    /// the just-completed speculative round at `anchor_position`.
    #[cfg(test)]
    pub(crate) fn replace_with_verified_prefix(
        &mut self,
        verified_taps: Vec<Vec<u16>>,
        committed_tokens: &[u32],
        anchor_position: usize,
    ) {
        self.taps_by_layer = verified_taps;
        self.token_ids.clear();
        self.token_ids.extend_from_slice(committed_tokens);
        self.first_position = anchor_position;
        self.prefix_before_first_position = None;
    }

    /// access-safemutable borrow of the underlying tap Vecs so `StatefulDecoderStack`
    /// can write verified taps directly into reusable storage before updating tokens.
    pub(crate) fn reset_for_verified_taps_write(
        &mut self,
        committed_tokens: &[u32],
        anchor_position: usize,
    ) -> &mut Vec<Vec<u16>> {
        self.token_ids.clear();
        self.token_ids.extend_from_slice(committed_tokens);
        self.first_position = anchor_position;
        self.prefix_before_first_position = None;
        &mut self.taps_by_layer
    }

    /// Trims `discard_count` unemitted trailing tokens (and their channel-major
    /// tap columns) when a reply terminates early on EOS or `max_output_tokens`,
    /// keeping the flushed drafter KV ledger aligned to the exact emitted reply.
    pub(crate) fn discard_trailing_tokens(&mut self, discard_count: usize) {
        let old_width = self.token_ids.len();
        if discard_count == 0 || old_width == 0 {
            return;
        }
        let kept_width = old_width.saturating_sub(discard_count);
        if kept_width == 0 {
            self.token_ids.clear();
            for tap_buffer in &mut self.taps_by_layer {
                tap_buffer.clear();
            }
            return;
        }
        for tap_buffer in &mut self.taps_by_layer {
            compact_channel_major_prefix_in_place(
                tap_buffer,
                self.hidden_channels,
                old_width,
                kept_width,
            );
        }
        self.token_ids.truncate(kept_width);
    }

    /// Appends `incoming_taps` (`[tap][hidden_channels * incoming_tokens.len()]`)
    /// at `incoming_first_pos`, trimming older columns once the buffer exceeds
    /// `sliding_window` while retaining `full_prompt_tokens[..first_position]`
    /// whenever `full_prompt_tokens` is provided.
    pub(crate) fn append_channel_major_taps(
        &mut self,
        incoming_taps: &[Vec<u16>],
        incoming_tokens: &[u32],
        incoming_first_pos: usize,
        full_prompt_tokens: Option<&[u32]>,
    ) {
        let incoming_width = incoming_tokens.len();
        if self.tap_count == 0 || incoming_width == 0 || incoming_taps.len() != self.tap_count {
            return;
        }
        let old_width = self.token_ids.len();
        let is_contiguous = old_width > 0 && self.first_position + old_width == incoming_first_pos;
        if !is_contiguous {
            self.first_position = incoming_first_pos;
            self.token_ids.clear();
            self.prefix_before_first_position = None;
            for tap_buffer in &mut self.taps_by_layer {
                tap_buffer.clear();
            }
        }
        let current_width = self.token_ids.len();
        let combined_width = current_width + incoming_width;
        let kept_width = combined_width.min(self.sliding_window);
        let dropped_width = combined_width - kept_width;

        merge_channel_major_taps(
            &mut self.taps_by_layer,
            incoming_taps,
            self.hidden_channels,
            current_width,
            incoming_width,
            kept_width,
            dropped_width,
        );
        self.advance_prefix_with_dropped_tokens(incoming_tokens, current_width, dropped_width);
        if dropped_width < current_width {
            self.token_ids.drain(0..dropped_width);
            self.token_ids.extend_from_slice(incoming_tokens);
        } else {
            self.token_ids.clear();
            self.token_ids
                .extend_from_slice(&incoming_tokens[dropped_width - current_width..]);
        }
        self.first_position += dropped_width;
        self.refresh_prefix_before_first_position(full_prompt_tokens);
    }

    /// Extends `prefix_before_first_position` with any contiguous buffered tokens
    /// sliding out of `sliding_window` during decode/copy steps (`full_prompt_tokens == None`)
    /// so `prefix_before_first_position.len()` stays strictly equal to `first_position`.
    fn advance_prefix_with_dropped_tokens(
        &mut self,
        incoming_tokens: &[u32],
        current_width: usize,
        dropped_width: usize,
    ) {
        if dropped_width == 0 {
            return;
        }
        if let Some(prefix) = self.prefix_before_first_position.as_mut() {
            if prefix.len() == self.first_position {
                if dropped_width <= current_width {
                    prefix.extend_from_slice(&self.token_ids[..dropped_width]);
                } else {
                    prefix.extend_from_slice(&self.token_ids);
                    prefix.extend_from_slice(&incoming_tokens[..dropped_width - current_width]);
                }
            } else {
                self.prefix_before_first_position = None;
            }
        }
    }

    fn refresh_prefix_before_first_position(&mut self, full_prompt_tokens: Option<&[u32]>) {
        if let Some(prompt_tokens) = full_prompt_tokens
            && self.first_position <= prompt_tokens.len()
        {
            self.prefix_before_first_position = Some(prompt_tokens[..self.first_position].to_vec());
        } else if self.first_position == 0 {
            self.prefix_before_first_position = Some(Vec::new());
        } else if self
            .prefix_before_first_position
            .as_ref()
            .is_some_and(|prefix| prefix.len() != self.first_position)
        {
            self.prefix_before_first_position = None;
        }
    }
}

fn compact_channel_major_prefix_in_place(
    tap_buffer: &mut Vec<u16>,
    hidden_channels: usize,
    old_width: usize,
    kept_width: usize,
) {
    if tap_buffer.len() != hidden_channels * old_width {
        tap_buffer.clear();
        return;
    }
    for channel_index in 1..hidden_channels {
        let src_start = channel_index * old_width;
        let dst_start = channel_index * kept_width;
        tap_buffer.copy_within(src_start..src_start + kept_width, dst_start);
    }
    tap_buffer.truncate(hidden_channels * kept_width);
}

fn merge_channel_major_taps(
    destinations: &mut [Vec<u16>],
    incoming_taps: &[Vec<u16>],
    hidden_channels: usize,
    old_width: usize,
    incoming_width: usize,
    kept_width: usize,
    dropped_width: usize,
) {
    if old_width == 0 && dropped_width == 0 {
        for (tap_index, destination) in destinations.iter_mut().enumerate() {
            destination.clear();
            destination.extend_from_slice(&incoming_taps[tap_index]);
        }
        return;
    }
    for (tap_index, destination) in destinations.iter_mut().enumerate() {
        let incoming = &incoming_taps[tap_index];
        let mut merged = Vec::with_capacity(hidden_channels * kept_width);
        for channel_index in 0..hidden_channels {
            let old_row = if old_width > 0 {
                &destination[channel_index * old_width..(channel_index + 1) * old_width]
            } else {
                &[]
            };
            let incoming_row =
                &incoming[channel_index * incoming_width..(channel_index + 1) * incoming_width];
            if dropped_width < old_width {
                merged.extend_from_slice(&old_row[dropped_width..]);
                merged.extend_from_slice(incoming_row);
            } else {
                merged.extend_from_slice(&incoming_row[dropped_width - old_width..]);
            }
        }
        *destination = merged;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_append_trim_and_discard_trailing_columns_preserving_channel_major_alignment() {
        let mut buffer = PendingTapBuffer::new(3, 5, 2);
        let full_prompt = [100_u32, 101, 102, 103, 104, 105, 106, 107];
        // Append 3 columns at position 2: tokens [102, 103, 104].
        let step_a = vec![
            vec![10, 11, 12, 20, 21, 22, 30, 31, 32],
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9],
        ];
        buffer.append_channel_major_taps(&step_a, &[102, 103, 104], 2, Some(&full_prompt));
        assert_eq!(buffer.first_pending_position(), 2);
        assert_eq!(buffer.pending_token_ids(), &[102, 103, 104]);
        assert_eq!(
            buffer.prefix_before_first_position(),
            Some(&[100_u32, 101][..])
        );

        // Append 3 more columns at position 5 into sliding_window=5 -> drops oldest 1 column (pos 2).
        let step_b = vec![
            vec![13, 14, 15, 23, 24, 25, 33, 34, 35],
            vec![10, 11, 12, 13, 14, 15, 16, 17, 18],
        ];
        buffer.append_channel_major_taps(&step_b, &[105, 106, 107], 5, Some(&full_prompt));
        assert_eq!(buffer.first_pending_position(), 3);
        assert_eq!(buffer.pending_token_ids(), &[103, 104, 105, 106, 107]);
        assert_eq!(
            buffer.prefix_before_first_position(),
            Some(&[100_u32, 101, 102][..])
        );
        assert_eq!(
            buffer.pending_taps()[0],
            vec![11, 12, 13, 14, 15, 21, 22, 23, 24, 25, 31, 32, 33, 34, 35]
        );

        // Boundary: discarding 2 unemitted trailing columns leaves exact 3 leading columns per channel.
        buffer.discard_trailing_tokens(2);
        assert_eq!(buffer.pending_token_ids(), &[103, 104, 105]);
        assert_eq!(
            buffer.pending_taps()[0],
            vec![11, 12, 13, 21, 22, 23, 31, 32, 33]
        );

        // Negative / full discard: discarding >= remaining length empties cleanly.
        buffer.discard_trailing_tokens(5);
        assert_eq!(buffer.pending_token_count(), 0);
        assert!(buffer.pending_taps()[0].is_empty());
    }

    #[test]
    fn should_advance_prefix_before_first_position_when_decode_taps_slide_past_window() {
        let mut buffer = PendingTapBuffer::new(2, 4, 1);
        let full_prompt = [10_u32, 11, 12, 13, 14, 15];
        buffer.append_channel_major_taps(
            &[vec![1, 2, 3, 4, 10, 20, 30, 40]],
            &[12, 13, 14, 15],
            2,
            Some(&full_prompt),
        );
        assert_eq!(buffer.first_pending_position(), 2);
        assert_eq!(
            buffer.prefix_before_first_position(),
            Some(&[10_u32, 11][..])
        );

        // Appending 3 decode/copy tokens without `full_prompt_tokens` drops [12, 13, 14]
        // and must extend `prefix_before_first_position` so `prefix.len() == first_position` (5).
        buffer.append_channel_major_taps(&[vec![5, 6, 7, 50, 60, 70]], &[16, 17, 18], 6, None);
        assert_eq!(buffer.first_pending_position(), 5);
        assert_eq!(buffer.pending_token_ids(), &[15, 16, 17, 18]);
        assert_eq!(
            buffer.prefix_before_first_position(),
            Some(&[10_u32, 11, 12, 13, 14][..])
        );

        // Non-contiguous gap without prompt tokens clears prefix rather than leaving stale length.
        buffer.append_channel_major_taps(&[vec![9, 90]], &[99], 20, None);
        assert_eq!(buffer.first_pending_position(), 20);
        assert_eq!(buffer.prefix_before_first_position(), None);
    }
}
