//! Which prompt spans one layer-at-a-time prefill runs (issues #1985 and
//! #2221).
//!
//! The spans are cut at the configured size and at the astro SSD prompt cache's
//! boundaries, with the resolver the astro SSD prompt cache's lookup expects. A prompt that
//! fits one span is a plan of one span: it is read the same way as a long
//! one, one layer at a time. The group stops at the prompt's end, or, while the astro SSD prompt cache
//! captures, after the span that ends one token short of a prompt that does
//! not fill its last block: that last token runs on its own so the partial
//! tail block is captured where the next request's lookup expects it.

use crate::qwen3_5_text::model::layer_major_prefill::LayerMajorSpan;
use engine_core::astro_ssd_prompt_cache::{
    astro_ssd_prompt_cache_boundary_completed_prefill_chunk_tokens,
    astro_ssd_prompt_cache_partial_tail_capture_end, next_unaligned_pinned_prefix_capture_end,
    resolve_prompt_prefill_chunk_span,
};

/// The spans one layer-major prefill runs and the cursor it advances to.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LayerMajorSpanPlan {
    pub group_end_token: usize,
    pub spans: Vec<LayerMajorSpan>,
}

impl LayerMajorSpanPlan {
    /// The most tokens one span runs, which bounds one forward's working
    /// memory.
    pub fn largest_span_token_count(&self) -> usize {
        let mut largest_span_token_count = 0;
        for span in &self.spans {
            largest_span_token_count =
                largest_span_token_count.max(span.end_token - span.start_token);
        }
        largest_span_token_count
    }

    /// The same plan cut down to its first `span_count` spans (at least one),
    /// read from `prefill_cursor`.
    #[must_use]
    pub fn limited_to_span_count(mut self, prefill_cursor: usize, span_count: usize) -> Self {
        let kept_span_count = span_count.max(1);
        if self.spans.len() > kept_span_count {
            self.spans.truncate(kept_span_count);
            if let Some(last_span) = self.spans.last_mut() {
                self.group_end_token = prefill_cursor + last_span.end_token;
                // The truncated last span now ends the group, so its end state
                // is captured directly from live decoder state instead of held
                // as an inner boundary snapshot across layers.
                last_span.ends_at_inner_boundary = false;
            }
        }
        self
    }

    /// The same plan cut down to its first span, read from `prefill_cursor`.
    ///
    /// Neural Engine programs choose their engines one prompt chunk at a
    /// time and time each chunk to learn whether they help, so while they
    /// are attached a prompt is read a span at a time: each span through
    /// every layer before the next. That costs nothing here, because the
    /// programs attach only while every layer is kept in memory and no layer
    /// is read from storage again for the next span.
    #[must_use]
    pub fn limited_to_first_span(self, prefill_cursor: usize) -> Self {
        self.limited_to_span_count(prefill_cursor, 1)
    }

    /// Cuts a single `>= 2 * tile_token_count` span into two `tile_token_count`-
    /// aligned sub-spans when pipelined Apple Neural Engine `Attention-IN`
    /// lookahead is active, unlocking Cross-Span + Cross-Layer `100%` ANE
    /// lookahead on single-chunk (`~2K–4K`) prompts while leaving multi-span
    /// (`>= 8K`, `50K`) plans untouched at full `4,096`-token spans.
    #[must_use]
    pub fn split_single_span_for_ane_lookahead(
        self,
        prefill_cursor: usize,
        tile_token_count: usize,
        capture_block_token_count: Option<usize>,
    ) -> Self {
        if self.spans.len() != 1 || tile_token_count == 0 {
            return self;
        }
        let span = &self.spans[0];
        let total_tokens = span.end_token.saturating_sub(span.start_token);
        if total_tokens < tile_token_count.saturating_mul(2) {
            return self;
        }
        let first_span_tokens = ((total_tokens / 2).saturating_add(tile_token_count / 2)
            / tile_token_count)
            .saturating_mul(tile_token_count)
            .clamp(tile_token_count, total_tokens - tile_token_count);
        let first_end_abs = prefill_cursor.saturating_add(first_span_tokens);
        let final_end_abs = prefill_cursor.saturating_add(total_tokens);
        let normalized_block =
            capture_block_token_count.filter(|block_token_count| *block_token_count > 0);
        spans_with_boundaries(
            prefill_cursor,
            &[first_end_abs, final_end_abs],
            normalized_block,
        )
    }

    /// Worst-case MLX workspace bytes this group holds simultaneously across
    /// decoder layers: every span's hidden states plus every buffered
    /// `astro_ssd_prompt_cache` boundary checkpoint.
    #[must_use]
    pub fn peak_workspace_bytes(
        &self,
        hidden_state_bytes_per_token: u64,
        boundary_snapshot_bytes: u64,
    ) -> u64 {
        layer_major_spans_peak_workspace_bytes(
            &self.spans,
            hidden_state_bytes_per_token,
            boundary_snapshot_bytes,
        )
    }

    /// Cuts the group to the longest non-empty prefix of spans whose peak
    /// buffered hidden-state and `astro_ssd_prompt_cache` checkpoint footprint
    /// fits within `maximum_workspace_bytes`. Always retains at least one span
    /// so every prompt makes forward progress.
    #[must_use]
    pub fn bounded_to_workspace_budget(
        self,
        prefill_cursor: usize,
        hidden_state_bytes_per_token: u64,
        boundary_snapshot_bytes: u64,
        maximum_workspace_bytes: u64,
    ) -> Self {
        if self.spans.len() <= 1 {
            return self;
        }
        let mut kept_span_count = 1_usize;
        let mut buffered_boundary_count = self.spans[0].interior_boundary_tokens.len() as u64;
        for span_index in 1..self.spans.len() {
            let previous_span = &self.spans[span_index - 1];
            let candidate_span = &self.spans[span_index];
            let next_boundary_count = buffered_boundary_count
                .saturating_add(u64::from(previous_span.ends_at_inner_boundary))
                .saturating_add(candidate_span.interior_boundary_tokens.len() as u64);
            let candidate_hidden_bytes =
                (candidate_span.end_token as u64).saturating_mul(hidden_state_bytes_per_token);
            let candidate_checkpoint_bytes =
                next_boundary_count.saturating_mul(boundary_snapshot_bytes);
            if candidate_hidden_bytes.saturating_add(candidate_checkpoint_bytes)
                > maximum_workspace_bytes
            {
                break;
            }
            buffered_boundary_count = next_boundary_count;
            kept_span_count = span_index + 1;
        }
        self.limited_to_span_count(prefill_cursor, kept_span_count)
    }
}

/// Worst-case MLX workspace bytes held across layers by `spans`: all span
/// hidden states plus every interior and inner-end `astro_ssd_prompt_cache`
/// boundary checkpoint.
#[must_use]
pub(in crate::qwen3_5_text::model) fn layer_major_spans_peak_workspace_bytes(
    spans: &[LayerMajorSpan],
    hidden_state_bytes_per_token: u64,
    boundary_snapshot_bytes: u64,
) -> u64 {
    let total_tokens = spans
        .last()
        .map_or(0_u64, |last_span| last_span.end_token as u64);
    let hidden_state_bytes = total_tokens.saturating_mul(hidden_state_bytes_per_token);
    let buffered_boundary_count: u64 = spans
        .iter()
        .map(|span| {
            (span.interior_boundary_tokens.len() as u64)
                .saturating_add(u64::from(span.ends_at_inner_boundary))
        })
        .fold(0_u64, u64::saturating_add);
    let checkpoint_bytes = buffered_boundary_count.saturating_mul(boundary_snapshot_bytes);
    hidden_state_bytes.saturating_add(checkpoint_bytes)
}

/// Plans the spans from `prefill_cursor`, or `None` when no token remains.
///
/// `capture_block_token_count` is the astro SSD prompt cache's block size when this
/// request captures, and `None` otherwise.
pub fn layer_major_span_plan(
    prefill_cursor: usize,
    prompt_token_count: usize,
    chunk_token_count: usize,
    capture_block_token_count: Option<usize>,
) -> Option<LayerMajorSpanPlan> {
    layer_major_span_plan_with_pinned_prefixes(
        prefill_cursor,
        prompt_token_count,
        chunk_token_count,
        capture_block_token_count,
        &[],
    )
}

/// Like [`layer_major_span_plan`], and stops the group early at the first
/// unaligned caller-pinned `cache_control` offset so cold prefill persists a
/// pinned partial tail right there.
pub fn layer_major_span_plan_with_pinned_prefixes(
    prefill_cursor: usize,
    prompt_token_count: usize,
    chunk_token_count: usize,
    capture_block_token_count: Option<usize>,
    pinned_prefix_token_offsets: &[usize],
) -> Option<LayerMajorSpanPlan> {
    layer_major_span_plan_up_to_frontier(
        prefill_cursor,
        prompt_token_count,
        prompt_token_count,
        chunk_token_count,
        capture_block_token_count,
        pinned_prefix_token_offsets,
    )
}

/// Like [`layer_major_span_plan_with_pinned_prefixes`], capping the planned
/// spans at `ready_token_frontier` (e.g., before an image currently encoding
/// on the Apple Neural Engine in the background, issue #3689) while anchoring
/// `tail_capture_end` to the true `prompt_token_count` so intermediate
/// frontiers never trigger premature partial-tail stops.
pub fn layer_major_span_plan_up_to_frontier(
    prefill_cursor: usize,
    prompt_token_count: usize,
    ready_token_frontier: usize,
    chunk_token_count: usize,
    capture_block_token_count: Option<usize>,
    pinned_prefix_token_offsets: &[usize],
) -> Option<LayerMajorSpanPlan> {
    let effective_end_token = prompt_token_count.min(ready_token_frontier);
    if prefill_cursor >= effective_end_token {
        return None;
    }
    // A zero block holds no boundary; the astro SSD prompt cache contract never makes one,
    // and the boundary arithmetic divides by it.
    let capture_block_token_count =
        capture_block_token_count.filter(|block_token_count| *block_token_count > 0);
    let tail_capture_end = capture_block_token_count.map(|block_token_count| {
        astro_ssd_prompt_cache_partial_tail_capture_end(prompt_token_count, block_token_count)
    });
    let mut span_ends = Vec::new();
    let mut span_start = prefill_cursor;
    while span_start < effective_end_token {
        let Some(resolved_span) = resolve_prompt_prefill_chunk_span(
            span_start,
            prompt_token_count,
            span_start
                .saturating_add(chunk_token_count.max(1))
                .min(effective_end_token),
            capture_block_token_count.is_some(),
            capture_block_token_count.is_some(),
            capture_block_token_count.unwrap_or(0),
        ) else {
            break;
        };
        let clamped_pinned_end = capture_block_token_count.and_then(|block_token_count| {
            next_unaligned_pinned_prefix_capture_end(
                span_start,
                resolved_span.requested_prefill_chunk_end,
                block_token_count,
                pinned_prefix_token_offsets,
            )
        });
        if let Some(pinned_end) = clamped_pinned_end {
            span_ends.push(pinned_end);
            break;
        }
        span_start = resolved_span.requested_prefill_chunk_end;
        span_ends.push(span_start);
        if span_start >= effective_end_token || Some(span_start) == tail_capture_end {
            break;
        }
    }
    if span_ends.is_empty() {
        return None;
    }
    Some(spans_with_boundaries(
        prefill_cursor,
        &span_ends,
        capture_block_token_count,
    ))
}

/// Turns absolute span ends into spans relative to the cursor, with the
/// astro SSD prompt cache boundaries each one captures.
fn spans_with_boundaries(
    prefill_cursor: usize,
    span_ends: &[usize],
    capture_block_token_count: Option<usize>,
) -> LayerMajorSpanPlan {
    let group_end_token = span_ends.last().copied().unwrap_or(prefill_cursor);
    let mut spans = Vec::with_capacity(span_ends.len());
    let mut span_start = prefill_cursor;
    for span_end in span_ends {
        let span_token_count = span_end - span_start;
        let mut interior_boundary_tokens =
            capture_block_token_count.map_or_else(Vec::new, |block_token_count| {
                astro_ssd_prompt_cache_boundary_completed_prefill_chunk_tokens(
                    span_start,
                    *span_end,
                    block_token_count,
                )
            });
        let ends_on_boundary = interior_boundary_tokens.last() == Some(&span_token_count);
        if ends_on_boundary {
            interior_boundary_tokens.pop();
        }
        spans.push(LayerMajorSpan {
            start_token: span_start - prefill_cursor,
            end_token: span_end - prefill_cursor,
            interior_boundary_tokens,
            ends_at_inner_boundary: ends_on_boundary && *span_end != group_end_token,
        });
        span_start = *span_end;
    }
    LayerMajorSpanPlan {
        group_end_token,
        spans,
    }
}

#[cfg(test)]
#[path = "layer_major_span_plan_tests.rs"]
mod tests;
