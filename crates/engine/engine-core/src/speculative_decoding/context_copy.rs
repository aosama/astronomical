//! Context copies: when the text's last few tokens already appeared earlier,
//! propose what followed them then. Code, lists, JSON tool arguments, and
//! unified diffs repeat whole runs that a learned drafter limited to its block
//! cannot reach.
//!
//! Provides two interfaces:
//! - `ContextCopier`: stateless-slice copier (backward-compatible with
//!   existing callers and tests).
//! - `IndexedSuffixProposer`: O(1) incremental dual 3-gram + 6-gram index with
//!   continuation cursor hint, post-edit realignment anchor, optional consensus
//!   mode, digit-token polynomial progression drafting, lazy cue-triggered
//!   JSON-escaped / unified-diff shadow suffix automata, and `propose_after`
//!   chaining for MTP / DFlash2.

use std::sync::Arc;

use super::edit_realignment::{EditRealigner, MINIMUM_ANCHOR_MATCH_LENGTH};
use super::numeric_progression::draft_numeric_progression;
use super::shadow_automaton::{ShadowCoordinator, ShadowKind, ShadowTokenCodec};
use super::suffix_index::{DEFAULT_MAXIMUM_MATCH_LENGTH, SuffixIndex, SuffixIndexConfig};

/// Minimum raw match length that skips checking shadow automata when a full
/// proposal was already found from the raw history.
const CONFIDENT_RAW_MATCH_SKIP_SHADOW_LENGTH: usize = 12;

/// Settings for the slice-based `ContextCopier`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextCopySettings {
    pub ngram: usize,
    pub minimum_match: usize,
    pub maximum_match: usize,
    pub window: usize,
    pub silence_asks: usize,
}

impl Default for ContextCopySettings {
    fn default() -> Self {
        Self {
            ngram: 3,
            minimum_match: 5,
            maximum_match: DEFAULT_MAXIMUM_MATCH_LENGTH,
            window: 4,
            silence_asks: 16,
        }
    }
}

/// One request's slice-based copy proposer, with memory of how its copies fared.
#[derive(Debug, Clone)]
pub struct ContextCopier {
    settings: ContextCopySettings,
    recent_kept_counts: Vec<usize>,
    silent_asks_left: usize,
}

impl ContextCopier {
    #[must_use]
    pub fn new(settings: ContextCopySettings) -> Self {
        Self {
            settings,
            recent_kept_counts: Vec::new(),
            silent_asks_left: 0,
        }
    }

    /// Up to `maximum_tokens` tokens that followed the best earlier match of
    /// `history`'s tail; empty when nothing matches well enough, or while the
    /// copier is silent.
    pub fn propose(&mut self, history: &[u32], maximum_tokens: usize) -> Vec<u32> {
        if maximum_tokens == 0 || history.len() <= self.settings.ngram {
            return Vec::new();
        }
        if self.silent_asks_left > 0 {
            self.silent_asks_left -= 1;
            return Vec::new();
        }
        let Some(continuation_start) = self.best_match_end(history) else {
            return Vec::new();
        };
        let copied_count = (history.len() - continuation_start).min(maximum_tokens);
        history[continuation_start..continuation_start + copied_count].to_vec()
    }

    /// Records how many of a proposal's tokens the round kept; a run of
    /// proposals that keep nothing silences the copier for a while.
    pub fn observe(&mut self, proposed_count: usize, kept_count: usize) {
        if proposed_count == 0 {
            return;
        }
        self.recent_kept_counts.push(kept_count);
        if self.recent_kept_counts.len() > self.settings.window {
            self.recent_kept_counts.remove(0);
        }
        let window_is_full = self.recent_kept_counts.len() >= self.settings.window;
        if window_is_full && self.recent_kept_counts.iter().all(is_zero) {
            self.silent_asks_left = self.settings.silence_asks;
            self.recent_kept_counts.clear();
        }
    }

    fn best_match_end(&self, history: &[u32]) -> Option<usize> {
        let ngram = self.settings.ngram;
        let tail = &history[history.len() - ngram..];
        let mut best: Option<(usize, usize)> = None;
        for match_end in (ngram..history.len()).rev() {
            if &history[match_end - ngram..match_end] != tail {
                continue;
            }
            let match_length = self.match_length(history, match_end);
            let is_longer = match best {
                None => true,
                Some((_, best_length)) => match_length > best_length,
            };
            if is_longer {
                best = Some((match_end, match_length));
            }
        }
        match best {
            Some((match_end, match_length)) if match_length >= self.settings.minimum_match => {
                Some(match_end)
            }
            _ => None,
        }
    }

    fn match_length(&self, history: &[u32], match_end: usize) -> usize {
        let mut length = 0;
        while length < self.settings.maximum_match
            && length < match_end
            && history[match_end - 1 - length] == history[history.len() - 1 - length]
        {
            length += 1;
        }
        length
    }
}

fn is_zero(kept_count: &usize) -> bool {
    *kept_count == 0
}

/// Which mechanism produced a `SuffixProposal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuffixProposalSource {
    RawSuffix,
    RealignedSuffix,
    NumericProgression,
    JsonShadow,
    DiffShadow,
}

/// One zero-GPU speculative continuation proposal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuffixProposal {
    pub tokens: Vec<u32>,
    pub match_length: usize,
    pub source: SuffixProposalSource,
}

/// Settings for `IndexedSuffixProposer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexedSuffixProposerConfig {
    pub minimum_match_length: usize,
    pub maximum_match_length: usize,
    pub consensus_single_minimum: usize,
    pub misses_before_quiet: u32,
    pub quiet_rounds: u32,
}

impl Default for IndexedSuffixProposerConfig {
    fn default() -> Self {
        Self {
            minimum_match_length: 3,
            maximum_match_length: DEFAULT_MAXIMUM_MATCH_LENGTH,
            consensus_single_minimum: 0,
            misses_before_quiet: 4,
            quiet_rounds: 8,
        }
    }
}

/// Incremental O(1) multi-gram suffix proposer with draft chaining, optional
/// digit-token polynomial drafting, and lazy JSON/diff shadow suffix automata.
#[derive(Debug)]
pub struct IndexedSuffixProposer {
    config: IndexedSuffixProposerConfig,
    suffix_index: SuffixIndex,
    edit_realigner: EditRealigner,
    digit_zero_token_id: Option<u32>,
    shadow: Option<ShadowCoordinator>,
    consecutive_raw_misses: u32,
    remaining_raw_quiet_rounds: u32,
    previous_round_accepted_whole: bool,
}

impl IndexedSuffixProposer {
    /// Creates an indexed proposer seeded with `prompt_tokens`.
    #[must_use]
    pub fn from_prompt(
        prompt_tokens: &[u32],
        config: IndexedSuffixProposerConfig,
        shadow_codec: Option<Arc<dyn ShadowTokenCodec>>,
        digit_zero_token_id: Option<u32>,
    ) -> Self {
        let index_config = SuffixIndexConfig {
            minimum_match_length: config.minimum_match_length,
            maximum_match_length: config.maximum_match_length,
            consensus_single_minimum: config.consensus_single_minimum,
        };
        let suffix_index = SuffixIndex::from_tokens(prompt_tokens, index_config);
        let shadow = shadow_codec.map(|codec| ShadowCoordinator::new(codec, prompt_tokens.len()));
        Self {
            config,
            suffix_index,
            edit_realigner: EditRealigner::new(),
            digit_zero_token_id,
            shadow,
            consecutive_raw_misses: 0,
            remaining_raw_quiet_rounds: 0,
            previous_round_accepted_whole: false,
        }
    }

    /// Appends committed reply tokens to the indexed history.
    pub fn extend_committed(&mut self, committed_tokens: &[u32]) {
        self.suffix_index.append(committed_tokens);
    }

    #[must_use]
    pub fn history(&self) -> &[u32] {
        self.suffix_index.history()
    }

    /// Whether the most recently observed proposal was accepted in full.
    #[must_use]
    pub const fn previous_round_accepted_whole(&self) -> bool {
        self.previous_round_accepted_whole
    }

    /// Proposes up to `maximum_tokens` continuation tokens from the committed
    /// history tail.
    pub fn propose(&mut self, maximum_tokens: usize) -> Option<SuffixProposal> {
        if self.remaining_raw_quiet_rounds > 0 {
            self.remaining_raw_quiet_rounds -= 1;
            return None;
        }
        self.propose_with_speculative_tail(&[], maximum_tokens)
    }

    /// Proposes up to `maximum_tokens` continuation tokens extending
    /// `speculative_tail` (for example an MTP or DFlash draft) without mutating
    /// committed history or cursor state.
    pub fn propose_after(
        &mut self,
        speculative_tail: &[u32],
        maximum_tokens: usize,
    ) -> Option<SuffixProposal> {
        if self.remaining_raw_quiet_rounds > 0 {
            return None;
        }
        self.propose_with_speculative_tail(speculative_tail, maximum_tokens)
    }

    /// Records verification outcome for a proposal so repeated misses pause
    /// raw proposals or silence false-positive shadow views independently.
    pub fn observe_outcome(
        &mut self,
        source: SuffixProposalSource,
        proposed_count: usize,
        accepted_count: usize,
    ) {
        self.previous_round_accepted_whole = proposed_count > 0 && accepted_count == proposed_count;
        match source {
            SuffixProposalSource::JsonShadow => {
                if let Some(shadow) = self.shadow.as_mut() {
                    shadow.observe(ShadowKind::JsonEscaped, proposed_count, accepted_count);
                }
            }
            SuffixProposalSource::DiffShadow => {
                if let Some(shadow) = self.shadow.as_mut() {
                    shadow.observe(ShadowKind::UnifiedDiff, proposed_count, accepted_count);
                }
            }
            SuffixProposalSource::RealignedSuffix => {
                self.edit_realigner
                    .observe_outcome(proposed_count, accepted_count);
            }
            SuffixProposalSource::RawSuffix | SuffixProposalSource::NumericProgression => {
                if accepted_count > 0 {
                    self.consecutive_raw_misses = 0;
                    return;
                }
                if proposed_count > 0 && self.config.misses_before_quiet > 0 {
                    self.consecutive_raw_misses += 1;
                    if self.consecutive_raw_misses >= self.config.misses_before_quiet {
                        self.consecutive_raw_misses = 0;
                        self.remaining_raw_quiet_rounds = self.config.quiet_rounds;
                    }
                }
            }
        }
    }

    fn propose_with_speculative_tail(
        &mut self,
        speculative_tail: &[u32],
        maximum_tokens: usize,
    ) -> Option<SuffixProposal> {
        if maximum_tokens == 0 {
            return None;
        }
        let committed_len = self.suffix_index.len();
        let raw_match = if speculative_tail.is_empty() {
            self.suffix_index.propose(maximum_tokens)
        } else {
            self.suffix_index
                .propose_after(speculative_tail, maximum_tokens)
        };

        let mut best_proposal = raw_match.map(|matched| SuffixProposal {
            tokens: matched.continuation_tokens,
            match_length: matched.match_length,
            source: SuffixProposalSource::RawSuffix,
        });
        best_proposal =
            self.apply_edit_realignment(best_proposal, speculative_tail, maximum_tokens);

        let numeric_candidate = self.try_numeric_progression(speculative_tail, maximum_tokens);
        if let Some(numeric_tokens) = numeric_candidate {
            let raw_len = best_proposal
                .as_ref()
                .map_or(0, |proposal| proposal.tokens.len());
            if numeric_tokens.len() >= raw_len {
                return Some(SuffixProposal {
                    tokens: numeric_tokens,
                    match_length: self.config.maximum_match_length,
                    source: SuffixProposalSource::NumericProgression,
                });
            }
        }

        // Skip shadow scanning when raw lookup already produced a confident
        // full-length continuation.
        let raw_is_confident_full = best_proposal.as_ref().is_some_and(|proposal| {
            proposal.tokens.len() >= maximum_tokens
                && proposal.match_length >= CONFIDENT_RAW_MATCH_SKIP_SHADOW_LENGTH
        });
        if raw_is_confident_full || self.shadow.is_none() {
            return best_proposal;
        }

        let shadow_match = self.try_shadow_match(speculative_tail, committed_len, maximum_tokens);
        if let Some(shadow) = shadow_match {
            let raw_match_length = best_proposal
                .as_ref()
                .map_or(0, |proposal| proposal.match_length);
            // Raw wins ties so verbatim copies never pay transformed-view drift.
            if best_proposal.is_none() || shadow.match_length > raw_match_length {
                best_proposal = Some(SuffixProposal {
                    tokens: shadow.continuation_tokens,
                    match_length: shadow.match_length,
                    source: match shadow.kind {
                        ShadowKind::JsonEscaped => SuffixProposalSource::JsonShadow,
                        ShadowKind::UnifiedDiff => SuffixProposalSource::DiffShadow,
                    },
                });
            }
        }
        best_proposal
    }

    fn apply_edit_realignment(
        &mut self,
        raw_proposal: Option<SuffixProposal>,
        speculative_tail: &[u32],
        maximum_tokens: usize,
    ) -> Option<SuffixProposal> {
        let raw_match_length = raw_proposal
            .as_ref()
            .map_or(0, |proposal| proposal.match_length);
        let current_query_end = self.suffix_index.len().saturating_sub(1);
        if speculative_tail.is_empty()
            && raw_match_length >= MINIMUM_ANCHOR_MATCH_LENGTH
            && let Some((source_end, query_end)) = self.suffix_index.cursor_positions()
            && query_end == current_query_end
        {
            self.edit_realigner
                .record_anchor(source_end, query_end, raw_match_length);
            return raw_proposal;
        }
        if raw_match_length >= MINIMUM_ANCHOR_MATCH_LENGTH {
            return raw_proposal;
        }
        let Some(realigned) = self.edit_realigner.propose(
            self.suffix_index.history(),
            speculative_tail,
            maximum_tokens,
            self.config.maximum_match_length,
        ) else {
            return raw_proposal;
        };
        if realigned.effective_match_length <= raw_match_length {
            return raw_proposal;
        }
        if speculative_tail.is_empty() && !self.suffix_index.is_empty() {
            self.suffix_index
                .sync_cursor(realigned.source_end_position, current_query_end);
        }
        Some(SuffixProposal {
            tokens: realigned.continuation_tokens,
            match_length: realigned.effective_match_length,
            source: SuffixProposalSource::RealignedSuffix,
        })
    }

    fn try_numeric_progression(
        &self,
        speculative_tail: &[u32],
        maximum_tokens: usize,
    ) -> Option<Vec<u32>> {
        let digit_zero = self.digit_zero_token_id?;
        let capped_tokens = maximum_tokens.min(16);
        let drafted = if speculative_tail.is_empty() {
            draft_numeric_progression(self.suffix_index.history(), digit_zero, capped_tokens)
        } else {
            let mut extended = self.suffix_index.history().to_vec();
            extended.extend_from_slice(speculative_tail);
            draft_numeric_progression(&extended, digit_zero, capped_tokens)
        };
        (!drafted.is_empty()).then_some(drafted)
    }

    fn try_shadow_match(
        &mut self,
        speculative_tail: &[u32],
        committed_len: usize,
        maximum_tokens: usize,
    ) -> Option<super::shadow_automaton::ShadowMatch> {
        let shadow = self.shadow.as_mut()?;
        let owned_extended;
        let query_history = if speculative_tail.is_empty() {
            self.suffix_index.history()
        } else {
            owned_extended = [self.suffix_index.history(), speculative_tail].concat();
            &owned_extended
        };
        shadow.propose(
            query_history,
            committed_len,
            self.config.minimum_match_length,
            self.config.maximum_match_length,
            maximum_tokens,
        )
    }
}
