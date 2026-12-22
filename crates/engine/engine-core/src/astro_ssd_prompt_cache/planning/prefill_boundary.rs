//! Arithmetic for aligning prompt processing with durable astro SSD prompt cache boundaries.
//!
//! Prefill with the `astro_ssd_prompt_cache` enabled is clamped to one boundary per forward. That keeps the
//! captured decoder state and token slice at the same exact point, and ensures a
//! required synchronous publication succeeds before processing can advance. A
//! dense model's layer-major prefill runs several such chunks as one forward
//! (issue #1985); it keeps each chunk's spans and checkpoints, so every block
//! still captures the state at its own boundary, and publishes them in order.

#[cfg(all(test, feature = "direct-mlx"))]
mod tests;

/// Returns local completed-token counts for every persistent astro SSD prompt cache
/// boundary crossed by one attempted prefill forward.
#[must_use]
pub fn astro_ssd_prompt_cache_boundary_completed_prefill_chunk_tokens(
    prefill_chunk_start: usize,
    prefill_chunk_end: usize,
    astro_ssd_prompt_cache_block_token_count: usize,
) -> Vec<usize> {
    if prefill_chunk_end <= prefill_chunk_start || astro_ssd_prompt_cache_block_token_count == 0 {
        return Vec::new();
    }

    let completed_astro_ssd_prompt_cache_block_count =
        prefill_chunk_start / astro_ssd_prompt_cache_block_token_count;
    let Some(mut absolute_astro_ssd_prompt_cache_boundary) =
        completed_astro_ssd_prompt_cache_block_count
            .checked_add(1)
            .and_then(|next_astro_ssd_prompt_cache_block_count| {
                next_astro_ssd_prompt_cache_block_count
                    .checked_mul(astro_ssd_prompt_cache_block_token_count)
            })
    else {
        return Vec::new();
    };
    let mut completed_prefill_chunk_tokens = Vec::new();
    while absolute_astro_ssd_prompt_cache_boundary <= prefill_chunk_end {
        completed_prefill_chunk_tokens
            .push(absolute_astro_ssd_prompt_cache_boundary - prefill_chunk_start);
        let Some(next_absolute_astro_ssd_prompt_cache_boundary) =
            absolute_astro_ssd_prompt_cache_boundary
                .checked_add(astro_ssd_prompt_cache_block_token_count)
        else {
            break;
        };
        absolute_astro_ssd_prompt_cache_boundary = next_absolute_astro_ssd_prompt_cache_boundary;
    }
    completed_prefill_chunk_tokens
}

/// Returns the prefill chunk end, with the `astro_ssd_prompt_cache` enabled, after both durable-boundary clamps.
///
/// Composes the two rules that must never be applied independently: at most one
/// durable block publication per forward, and a terminal chunk that stops one
/// token short of a non-aligned prompt so the captured partial tail stays
/// probeable by the generation-start lookup. Both Qwen3.5 engines must call this
/// one function — the composition itself is the correctness contract.
#[must_use]
pub fn astro_ssd_prompt_cache_clamped_prefill_chunk_end(
    prefill_chunk_start: usize,
    requested_prefill_chunk_end: usize,
    prompt_token_count: usize,
    astro_ssd_prompt_cache_block_token_count: usize,
) -> usize {
    // The boundary clamp only intervenes when one forward would publish more
    // than one durable block; crossing exactly one boundary is the normal
    // cadence and must not split the configured chunk.
    let mut clamped_prefill_chunk_end =
        if astro_ssd_prompt_cache_boundary_completed_prefill_chunk_tokens(
            prefill_chunk_start,
            requested_prefill_chunk_end,
            astro_ssd_prompt_cache_block_token_count,
        )
        .len()
            <= 1
        {
            requested_prefill_chunk_end
        } else {
            astro_ssd_prompt_cache_boundary_clamped_prefill_chunk_end(
                prefill_chunk_start,
                requested_prefill_chunk_end,
                astro_ssd_prompt_cache_block_token_count,
            )
        };
    let partial_tail_capture_end = astro_ssd_prompt_cache_partial_tail_capture_end(
        prompt_token_count,
        astro_ssd_prompt_cache_block_token_count,
    );
    if clamped_prefill_chunk_end == prompt_token_count
        && partial_tail_capture_end < prompt_token_count
        && prefill_chunk_start < partial_tail_capture_end
    {
        clamped_prefill_chunk_end = partial_tail_capture_end;
    }
    clamped_prefill_chunk_end
}

/// Returns the prefill end position a partial tail can be durably captured from.
///
/// The generation-start lookup never consumes the final prompt token: the
/// terminal forward must process it to produce the first logits. A tail saved
/// through that token could therefore never be probed again, so capture stops
/// one token short — exactly the partial-tail probe's retained-suffix rule —
/// and the single remaining token belongs to the normal prefill path.
#[must_use]
pub fn astro_ssd_prompt_cache_partial_tail_capture_end(
    prompt_token_count: usize,
    astro_ssd_prompt_cache_block_token_count: usize,
) -> usize {
    if prompt_token_count.is_multiple_of(astro_ssd_prompt_cache_block_token_count) {
        prompt_token_count
    } else {
        prompt_token_count.saturating_sub(1)
    }
}

/// Clamps an attempted prefill chunk, with the `astro_ssd_prompt_cache` enabled, so it can publish at most one
/// mandatory persistent astro SSD prompt cache boundary.
#[must_use]
pub fn astro_ssd_prompt_cache_boundary_clamped_prefill_chunk_end(
    prefill_chunk_start: usize,
    requested_prefill_chunk_end: usize,
    astro_ssd_prompt_cache_block_token_count: usize,
) -> usize {
    if requested_prefill_chunk_end <= prefill_chunk_start
        || astro_ssd_prompt_cache_block_token_count == 0
    {
        return requested_prefill_chunk_end;
    }
    // Integer division identifies the block containing the current cursor; the
    // next multiple is the earliest boundary this forward is allowed to cross.
    let Some(next_astro_ssd_prompt_cache_boundary) = (prefill_chunk_start
        / astro_ssd_prompt_cache_block_token_count)
        .checked_add(1)
        .and_then(|next_boundary_block_count| {
            next_boundary_block_count.checked_mul(astro_ssd_prompt_cache_block_token_count)
        })
    else {
        return requested_prefill_chunk_end;
    };
    requested_prefill_chunk_end.min(next_astro_ssd_prompt_cache_boundary)
}

/// The next prompt-prefill chunk span: `None` when no prompt work is pending, otherwise the configured
/// chunk end clamped at the durable astro SSD prompt cache boundary when one applies.
///
/// The boundary clamp was silently discarded once by an innocent refactor, so
/// the whole span resolution — availability, permission, and clamp — lives in this one
/// tested pure function.
///
/// Only the direct-MLX Qwen3.5 engine consumes the resolved span, so the
/// resolver and its span stay feature-gated with them.
#[must_use]
#[cfg(feature = "direct-mlx")]
pub fn resolve_prompt_prefill_chunk_span(
    prefill_cursor: usize,
    prompt_token_count: usize,
    configured_prompt_processing_chunk_end: usize,
    astro_ssd_prompt_cache_available: bool,
    can_use_astro_ssd_prompt_cache: bool,
    astro_ssd_prompt_cache_block_token_count: usize,
) -> Option<ResolvedPrefillChunkSpan> {
    if prefill_cursor >= prompt_token_count {
        return None;
    }
    let prefill_start = prefill_cursor;
    let requested_prefill_chunk_end =
        if astro_ssd_prompt_cache_available && can_use_astro_ssd_prompt_cache {
            astro_ssd_prompt_cache_clamped_prefill_chunk_end(
                prefill_start,
                configured_prompt_processing_chunk_end,
                prompt_token_count,
                astro_ssd_prompt_cache_block_token_count,
            )
        } else {
            configured_prompt_processing_chunk_end
        };
    Some(ResolvedPrefillChunkSpan {
        prefill_start,
        requested_prefill_chunk_end,
        attempted_prefill_chunk_token_count: requested_prefill_chunk_end - prefill_start,
    })
}

/// Returns the smallest unaligned pinned prefix breakpoint inside
/// `(prefill_start, max_end]` so cold prefill can stop and persist a pinned
/// partial tail at an explicit `cache_control` offset. Block-aligned offsets
/// are skipped because full blocks already capture automatically.
#[must_use]
pub fn next_unaligned_pinned_prefix_capture_end(
    prefill_start: usize,
    max_end: usize,
    astro_ssd_prompt_cache_block_token_count: usize,
    pinned_prefix_token_offsets: &[usize],
) -> Option<usize> {
    if max_end <= prefill_start || astro_ssd_prompt_cache_block_token_count == 0 {
        return None;
    }
    pinned_prefix_token_offsets
        .iter()
        .copied()
        .filter(|offset| {
            *offset > prefill_start
                && *offset <= max_end
                && !offset.is_multiple_of(astro_ssd_prompt_cache_block_token_count)
        })
        .min()
}

/// One resolved prompt-prefill chunk: its inclusive start, its (possibly
/// clamped at an `astro_ssd_prompt_cache` boundary) exclusive end, and the token count the engines log and
/// admit against.
#[cfg(feature = "direct-mlx")]
pub struct ResolvedPrefillChunkSpan {
    pub prefill_start: usize,
    pub requested_prefill_chunk_end: usize,
    pub attempted_prefill_chunk_token_count: usize,
}
