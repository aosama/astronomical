//! Pure `astro_ssd_prompt_cache` prefill checkpoint stop-position planning
//! and image-pad counting.

/// Counts `<|image_pad|>` placeholders inside `tokens` so vision encoding can
/// be skipped when all images are covered by a restored prefix, or resumed at
/// the exact remaining visual row offset when only earlier images were restored.
#[must_use]
pub fn count_image_pad_tokens(tokens: &[u32], image_pad_token_id: Option<u32>) -> usize {
    let Some(pad_id) = image_pad_token_id else {
        return 0;
    };
    tokens
        .iter()
        .filter(|&&token_id| token_id == pad_id)
        .count()
}

/// Builds ascending, deduplicated prefill stop positions strictly inside
/// `(start_position, prompt_len]` so prefill halts cleanly at every complete
/// `astro_ssd_prompt_cache` block boundary, explicit pinned checkpoint,
/// probeable partial-tail boundary (`prompt_len - 1` when unaligned), and
/// final prompt token.
#[must_use]
pub fn plan_prefill_stop_positions(
    start_position: usize,
    prompt_len: usize,
    block_token_count: Option<usize>,
    pinned_prefix_token_offsets: &[usize],
) -> Vec<usize> {
    if start_position >= prompt_len {
        return Vec::new();
    }
    let Some(block_size) = block_token_count.filter(|&size| size > 0) else {
        return vec![prompt_len];
    };
    let mut stops = Vec::new();
    let mut boundary = ((start_position / block_size) + 1).saturating_mul(block_size);
    while boundary < prompt_len {
        stops.push(boundary);
        let Some(next_boundary) = boundary.checked_add(block_size) else {
            break;
        };
        boundary = next_boundary;
    }
    for &pinned_offset in pinned_prefix_token_offsets {
        if pinned_offset > start_position && pinned_offset < prompt_len {
            stops.push(pinned_offset);
        }
    }
    // Mirrors `astro_ssd_prompt_cache_partial_tail_capture_end`: stop one token
    // short of an unaligned prompt so the captured partial tail remains
    // probeable by generation-start lookup while the final token produces logits.
    let partial_tail_end = if prompt_len.is_multiple_of(block_size) {
        prompt_len
    } else {
        prompt_len.saturating_sub(1)
    };
    if partial_tail_end > start_position && partial_tail_end < prompt_len {
        stops.push(partial_tail_end);
    }
    stops.push(prompt_len);
    stops.sort_unstable();
    stops.dedup();
    stops
}

/// Returns the next stop position strictly greater than `prompt_cursor`, or
/// `prompt_len` when no earlier checkpoint remains.
#[must_use]
pub fn next_prefill_stop_position(
    prompt_cursor: usize,
    stop_positions: &[usize],
    prompt_len: usize,
) -> usize {
    for &stop in stop_positions {
        if stop > prompt_cursor {
            return stop.min(prompt_len);
        }
    }
    prompt_len
}

#[cfg(test)]
#[path = "prefill_stops_tests.rs"]
mod prefill_stops_tests;
