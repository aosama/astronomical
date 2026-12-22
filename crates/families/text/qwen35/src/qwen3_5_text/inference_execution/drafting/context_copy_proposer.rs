//! Zero-GPU-cost context-copy speculative draft proposer for Qwen3.5 / Qwen4.
//!
//! Delegates indexing, sequential continuation cursor tracking, digit-token
//! polynomial progression drafting, and lazy JSON-escaped / unified-diff
//! shadow suffix automata to `engine_core::speculative_decoding::context_copy`.
//! This module owns only Qwen3.5 serving admission policy (narrow vs. wide
//! verbatim windowing, standalone vs. chained MTP extension thresholds, and
//! DFlash2 skip thresholds).

use engine_core::speculative_decoding::context_copy::{
    IndexedSuffixProposer, IndexedSuffixProposerConfig, SuffixProposal, SuffixProposalSource,
};
use engine_core::speculative_decoding::draft_policy::DraftPolicy;

use crate::qwen3_5_core::text::shadow_codec::SuffixShadowResources;
use crate::qwen3_5_text::model::Qwen3_5Model;

use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest;

pub(in crate::qwen3_5_text) const MAXIMUM_WIDE_COPY_TOKENS: usize = 15;
const NARROW_COPY_TOKENS: usize = 7;
const MAXIMUM_MATCH_LENGTH: usize = 64;
/// Minimum verbatim match length (paired with a full-accept previous round) to
/// widen resident copy windows from 7 to 15 tokens; avoids waiting 64 tokens
/// between short in-place edits while keeping `RealignedSuffix` narrow (#3448).
const MINIMUM_WIDE_COPY_MATCH_LENGTH: usize = 16;
/// Minimum raw match length for standalone copy (skipping the MTP head or
/// DFlash2 drafter). Kept at 12 so ordinary non-repeating code never pays a
/// false multi-row MoE verify pass, while 6-gram + cursor indexing guarantees
/// real copies in 5K–128K prompts are never evicted by common code trigrams.
const MINIMUM_STANDALONE_RAW_MATCH_LENGTH: usize = 12;
/// Minimum shadow (JSON-escaped / unified-diff) match length for standalone copy.
const MINIMUM_STANDALONE_SHADOW_MATCH_LENGTH: usize = 8;
/// Minimum raw match length for chaining suffix tokens onto an MTP draft tail.
const MINIMUM_CHAINED_RAW_MATCH_LENGTH: usize = 10;
/// Minimum shadow match length for chaining onto an MTP draft tail.
const MINIMUM_CHAINED_SHADOW_MATCH_LENGTH: usize = 6;
/// Minimum copied tokens required to skip a DFlash2 drafter forward.
const MINIMUM_DFLASH_SKIP_TOKENS: usize = 4;
const MINIMUM_COPY_TOKENS: usize = 2;
const MISSES_BEFORE_QUIET: u32 = 4;
const QUIET_CYCLES: u32 = 8;

/// A suffix extension proposed to follow a neural draft (`MTP` or `DFlash2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::qwen3_5_text) struct SuffixDraftExtension {
    pub tokens: Vec<u32>,
    pub source: SuffixProposalSource,
}

/// Request-scoped suffix-matching draft proposer wrapping `engine-core`'s
/// `IndexedSuffixProposer`.
#[derive(Debug)]
pub(in crate::qwen3_5_text) struct ContextCopyProposer {
    wide_window_enabled: bool,
    inner: IndexedSuffixProposer,
    last_standalone_source: Option<SuffixProposalSource>,
    last_standalone_match_length: Option<usize>,
}

impl ContextCopyProposer {
    /// Builds an indexed proposer for `active_request` using the loaded model's
    /// wide-window capability and shared tokenizer shadow resources.
    #[must_use]
    pub(in crate::qwen3_5_text) fn for_request(
        model: &Qwen3_5Model,
        active_request: &Qwen3_5EngineRequest,
    ) -> Self {
        Self::from_prompt(
            &active_request.input_token_ids,
            model.supports_wide_context_copy_window(),
            model
                .base
                .optional_accelerators
                .suffix_shadow_resources
                .as_ref(),
        )
    }

    /// Remaining output token budget after the current round's anchor token,
    /// also bounded by the active thinking budget so a drafted round never
    /// forwards past `ForcingTransition`.
    #[must_use]
    pub(in crate::qwen3_5_text) fn remaining_draft_budget(
        active_request: &Qwen3_5EngineRequest,
    ) -> usize {
        let remaining_output_tokens = usize::from(
            active_request
                .maximum_output_tokens
                .saturating_sub(active_request.generated_token_count.saturating_add(1)),
        );
        match active_request.remaining_thinking_tokens_after_next() {
            Some(remaining_thinking_tokens) => {
                remaining_output_tokens.min(remaining_thinking_tokens)
            }
            None => remaining_output_tokens,
        }
    }

    /// Builds an indexed proposer over `prompt_token_ids`. When
    /// `wide_window_enabled` is true (resident target supporting 16-row
    /// verification), consecutive verbatim full-accept runs widen from 7 to 15
    /// proposed tokens.
    #[must_use]
    pub(in crate::qwen3_5_text) fn from_prompt(
        prompt_token_ids: &[u32],
        wide_window_enabled: bool,
        shadow_resources: Option<&SuffixShadowResources>,
    ) -> Self {
        let config = IndexedSuffixProposerConfig {
            minimum_match_length: 3,
            maximum_match_length: MAXIMUM_MATCH_LENGTH,
            consensus_single_minimum: 0,
            misses_before_quiet: MISSES_BEFORE_QUIET,
            quiet_rounds: QUIET_CYCLES,
        };
        let shadow_codec = shadow_resources.map(|resources| resources.codec.clone());
        let digit_zero_token_id =
            shadow_resources.and_then(|resources| resources.digit_zero_token_id);
        Self {
            wide_window_enabled,
            inner: IndexedSuffixProposer::from_prompt(
                prompt_token_ids,
                config,
                shadow_codec,
                digit_zero_token_id,
            ),
            last_standalone_source: None,
            last_standalone_match_length: None,
        }
    }

    /// Appends newly committed reply tokens to the searchable history.
    pub(in crate::qwen3_5_text) fn extend_committed(&mut self, committed_token_ids: &[u32]) {
        self.inner.extend_committed(committed_token_ids);
    }

    /// Proposes up to `token_limit` standalone draft tokens (skipping the MTP
    /// head) when a high-confidence raw, shadow, or numeric continuation matches.
    pub(in crate::qwen3_5_text) fn propose(&mut self, token_limit: usize) -> Vec<u32> {
        self.propose_with_match_length(token_limit)
            .map_or_else(Vec::new, |(tokens, _)| tokens)
    }

    /// Proposes standalone copy tokens only when `policy`'s calibrated rate for
    /// this match-length bucket beats the neural drafter by the safety margin.
    pub(in crate::qwen3_5_text) fn propose_with_policy(
        &mut self,
        token_limit: usize,
        policy: &DraftPolicy,
        neural_expected_rate_tok_per_ms: f64,
    ) -> Vec<u32> {
        let Some((tokens, match_length)) = self.propose_with_match_length(token_limit) else {
            return Vec::new();
        };
        if !policy.should_prefer_context_copy(
            match_length,
            tokens.len(),
            neural_expected_rate_tok_per_ms,
        ) {
            self.last_standalone_source = None;
            self.last_standalone_match_length = None;
            return Vec::new();
        }
        tokens
    }

    fn propose_with_match_length(&mut self, token_limit: usize) -> Option<(Vec<u32>, usize)> {
        self.last_standalone_source = None;
        self.last_standalone_match_length = None;
        if token_limit < MINIMUM_COPY_TOKENS {
            return None;
        }
        let max_request = if self.wide_window_enabled && self.inner.previous_round_accepted_whole()
        {
            token_limit.min(MAXIMUM_WIDE_COPY_TOKENS)
        } else {
            token_limit.min(NARROW_COPY_TOKENS)
        };
        let mut proposal = self.inner.propose(max_request)?;
        if !meets_standalone_threshold(&proposal) {
            return None;
        }
        let allowed_count = if self.wide_window_enabled
            && self.inner.previous_round_accepted_whole()
            && proposal.source != SuffixProposalSource::RealignedSuffix
            && proposal.match_length >= MINIMUM_WIDE_COPY_MATCH_LENGTH
        {
            token_limit.min(MAXIMUM_WIDE_COPY_TOKENS)
        } else {
            token_limit.min(NARROW_COPY_TOKENS)
        };
        proposal.tokens.truncate(allowed_count);
        if proposal.tokens.len() < MINIMUM_COPY_TOKENS {
            return None;
        }
        self.last_standalone_source = Some(proposal.source);
        self.last_standalone_match_length = Some(proposal.match_length);
        Some((proposal.tokens, proposal.match_length))
    }

    /// Proposes up to `extra_limit` free suffix tokens to chain after an MTP
    /// draft tail within the same target verification window.
    pub(in crate::qwen3_5_text) fn propose_after_draft(
        &mut self,
        draft_token_ids: &[u32],
        extra_limit: usize,
    ) -> Option<SuffixDraftExtension> {
        if extra_limit < MINIMUM_COPY_TOKENS || draft_token_ids.is_empty() {
            return None;
        }
        let proposal = self.inner.propose_after(draft_token_ids, extra_limit)?;
        if !meets_chained_threshold(&proposal) || proposal.tokens.len() < MINIMUM_COPY_TOKENS {
            return None;
        }
        Some(SuffixDraftExtension {
            tokens: proposal.tokens,
            source: proposal.source,
        })
    }

    /// Proposes a standalone copied chain strong enough to skip a DFlash2
    /// drafter forward altogether, gated by `policy`'s calibrated rate margin.
    pub(in crate::qwen3_5_text) fn propose_for_dflash_skip_with_policy(
        &mut self,
        token_limit: usize,
        policy: &DraftPolicy,
        neural_expected_rate_tok_per_ms: f64,
    ) -> Vec<u32> {
        let candidate = if token_limit >= MINIMUM_DFLASH_SKIP_TOKENS {
            self.propose_with_policy(token_limit, policy, neural_expected_rate_tok_per_ms)
        } else {
            Vec::new()
        };
        self.accept_dflash_skip_or_clear(candidate)
    }

    /// Proposes a standalone copied chain strong enough to skip a DFlash2
    /// drafter forward altogether, saving drafter GPU time on verbatim copies,
    /// JSON-escaped tool arguments, and unified diffs.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(in crate::qwen3_5_text) fn propose_for_dflash_skip(
        &mut self,
        token_limit: usize,
    ) -> Vec<u32> {
        let candidate = if token_limit >= MINIMUM_DFLASH_SKIP_TOKENS {
            self.propose(token_limit)
        } else {
            Vec::new()
        };
        self.accept_dflash_skip_or_clear(candidate)
    }

    fn accept_dflash_skip_or_clear(&mut self, proposal_tokens: Vec<u32>) -> Vec<u32> {
        if proposal_tokens.len() < MINIMUM_DFLASH_SKIP_TOKENS {
            self.last_standalone_source = None;
            self.last_standalone_match_length = None;
            return Vec::new();
        }
        proposal_tokens
    }

    /// Match length of the most recent standalone proposal, if any.
    #[must_use]
    pub(in crate::qwen3_5_text) fn take_last_standalone_match_length(&mut self) -> Option<usize> {
        self.last_standalone_match_length.take()
    }

    /// Records verification outcome for the most recent standalone proposal.
    pub(in crate::qwen3_5_text) fn observe_round(
        &mut self,
        accepted_draft_count: usize,
        proposed_draft_count: usize,
    ) {
        let source = self
            .last_standalone_source
            .take()
            .unwrap_or(SuffixProposalSource::RawSuffix);
        self.inner
            .observe_outcome(source, proposed_draft_count, accepted_draft_count);
    }

    /// Records verification outcome for a chained suffix extension.
    pub(in crate::qwen3_5_text) fn observe_extension(
        &mut self,
        source: SuffixProposalSource,
        accepted_extension_count: usize,
        proposed_extension_count: usize,
    ) {
        self.inner
            .observe_outcome(source, proposed_extension_count, accepted_extension_count);
    }
}

fn meets_standalone_threshold(proposal: &SuffixProposal) -> bool {
    match proposal.source {
        SuffixProposalSource::RawSuffix | SuffixProposalSource::RealignedSuffix => {
            proposal.match_length >= MINIMUM_STANDALONE_RAW_MATCH_LENGTH
        }
        SuffixProposalSource::JsonShadow | SuffixProposalSource::DiffShadow => {
            proposal.match_length >= MINIMUM_STANDALONE_SHADOW_MATCH_LENGTH
        }
        SuffixProposalSource::NumericProgression => proposal.tokens.len() >= MINIMUM_COPY_TOKENS,
    }
}

fn meets_chained_threshold(proposal: &SuffixProposal) -> bool {
    match proposal.source {
        SuffixProposalSource::RawSuffix | SuffixProposalSource::RealignedSuffix => {
            proposal.match_length >= MINIMUM_CHAINED_RAW_MATCH_LENGTH
        }
        SuffixProposalSource::JsonShadow | SuffixProposalSource::DiffShadow => {
            proposal.match_length >= MINIMUM_CHAINED_SHADOW_MATCH_LENGTH
        }
        SuffixProposalSource::NumericProgression => proposal.tokens.len() >= MINIMUM_COPY_TOKENS,
    }
}

#[cfg(test)]
#[path = "context_copy_proposer_tests.rs"]
mod context_copy_proposer_tests;
