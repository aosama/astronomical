//! Pure planning for the partial-tail astro SSD prompt cache capture, used by the
//! text engine: which tail span a terminal prefill chunk
//! can capture, which causal input the tail block binds, and the tail block's
//! identity. Extraction and publication of the tail live in
//! `text_generation::astro_ssd_prompt_cache_capture::tail_capture`.

use crate::astro_ssd_prompt_cache::block_causal_input::AstroSsdPromptCacheBlockCausalInput;
use crate::astro_ssd_prompt_cache::block_key::{
    AstroSsdPromptCacheBlockKey, AstroSsdPromptCacheBlockKeyError,
};
use crate::astro_ssd_prompt_cache::model_contract::AstroSsdPromptCacheModelContract;

/// Token geometry of the partial tail one terminal prefill chunk can capture.
#[derive(Debug, Eq, PartialEq)]
pub struct PromptTailCaptureSpan {
    pub tail_capture_end: usize,
    pub tail_block_start: usize,
    pub tail_block_index: usize,
    pub astro_ssd_prompt_cache_block_token_count: usize,
}

/// Outcome of resolving the causal input bound into the tail block identity.
#[derive(Debug)]
pub enum TailBlockCausalInputResolution<'a> {
    Planned(&'a AstroSsdPromptCacheBlockCausalInput),
    EmptyFallback,
    MissingFromPlan,
}

/// Computes the token span of the partial tail a terminal prefill chunk can
/// capture, or `None` when this chunk ends anywhere but the capture boundary.
pub fn prompt_tail_capture_span(
    can_use_astro_ssd_prompt_cache: bool,
    prompt_token_count: usize,
    astro_ssd_prompt_cache_block_token_count: usize,
    prefill_end: usize,
) -> Option<PromptTailCaptureSpan> {
    prompt_tail_capture_span_for_position(
        can_use_astro_ssd_prompt_cache,
        prompt_token_count,
        astro_ssd_prompt_cache_block_token_count,
        prefill_end,
        false,
    )
}

/// Like [`prompt_tail_capture_span`], and additionally accepts an interior
/// unaligned `prefill_end` when the caller explicitly marked that offset as a
/// pinned `cache_control` breakpoint.
pub fn prompt_tail_capture_span_for_position(
    can_use_astro_ssd_prompt_cache: bool,
    prompt_token_count: usize,
    astro_ssd_prompt_cache_block_token_count: usize,
    prefill_end: usize,
    is_pinned_breakpoint: bool,
) -> Option<PromptTailCaptureSpan> {
    if !can_use_astro_ssd_prompt_cache || astro_ssd_prompt_cache_block_token_count == 0 {
        return None;
    }
    let tail_capture_end = crate::astro_ssd_prompt_cache_partial_tail_capture_end(
        prompt_token_count,
        astro_ssd_prompt_cache_block_token_count,
    );
    let is_interior_pinned_boundary =
        is_pinned_breakpoint && prefill_end > 0 && prefill_end < prompt_token_count;
    if prefill_end != tail_capture_end && !is_interior_pinned_boundary {
        return None;
    }
    let tail_token_count = prefill_end % astro_ssd_prompt_cache_block_token_count;
    if tail_token_count == 0 {
        return None;
    }
    let tail_block_index = prefill_end / astro_ssd_prompt_cache_block_token_count;
    let tail_block_start = tail_block_index * astro_ssd_prompt_cache_block_token_count;
    Some(PromptTailCaptureSpan {
        tail_capture_end: prefill_end,
        tail_block_start,
        tail_block_index,
        astro_ssd_prompt_cache_block_token_count,
    })
}

/// Resolves the causal input bound into the tail block identity: the plan
/// entry for the tail block, the empty fallback when the request carries no
/// causal-input plan at all.
pub fn resolve_tail_block_causal_input<'a>(
    planned_block_causal_inputs: &'a [AstroSsdPromptCacheBlockCausalInput],
    tail_block_index: usize,
) -> TailBlockCausalInputResolution<'a> {
    if planned_block_causal_inputs.is_empty() {
        return TailBlockCausalInputResolution::EmptyFallback;
    }
    match planned_block_causal_inputs.get(tail_block_index) {
        Some(tail_block_causal_input) => {
            TailBlockCausalInputResolution::Planned(tail_block_causal_input)
        }
        None => TailBlockCausalInputResolution::MissingFromPlan,
    }
}

/// Builds the content-addressed identity of the tail block: a root identity
/// when the request restored no parent block, a chained child identity
/// otherwise.
pub fn build_tail_block_key(
    astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
    tail_tokens: &[u32],
    tail_block_causal_input: &AstroSsdPromptCacheBlockCausalInput,
    parent_block_key: Option<&AstroSsdPromptCacheBlockKey>,
) -> Result<AstroSsdPromptCacheBlockKey, AstroSsdPromptCacheBlockKeyError> {
    match parent_block_key {
        None => AstroSsdPromptCacheBlockKey::for_root_block_with_causal_input(
            astro_ssd_prompt_cache_model_contract,
            tail_tokens,
            tail_block_causal_input,
        ),
        Some(parent_block_key) => {
            parent_block_key.for_child_block_with_causal_input(tail_tokens, tail_block_causal_input)
        }
    }
}

#[cfg(test)]
#[path = "tail_capture_planning_tests.rs"]
mod tail_capture_planning_tests;
