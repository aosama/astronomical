//! Zero-GPU-cost context-copy (3-gram suffix lookup) speculative draft proposer.
//!
//! Matching algorithm adapted from TensorFold's `SuffixLookupProposer` (MIT)
//! and oMLX's `ContextCopy` (`omlx/patches/mlx_lm_mtp/context_copy.py`,
//! Apache-2.0): indexes the prompt and committed reply tokens with 20-bit-packed
//! 3-gram keys, searches at most the 32 most recent occurrences for the longest
//! backward suffix match up to 64 tokens, requires at least a 12-token match,
//! and proposes up to 7 tokens (or up to 15 tokens during verbatim full-accept
//! runs when the target supports 16-row verification windows). Pauses for 8
//! rounds after 4 consecutive zero-accept rounds. Because every proposed token
//! is verified by the target model, output quality is bit-exact.

use std::collections::HashMap;

pub(in crate::qwen3_5_text) const MAXIMUM_WIDE_COPY_TOKENS: usize = 15;
const NARROW_COPY_TOKENS: usize = 7;
const MAXIMUM_MATCH_LENGTH: usize = 64;
const MINIMUM_ENTER_MATCH_LENGTH: usize = 12;
const MINIMUM_COPY_TOKENS: usize = 2;
const MAXIMUM_CANDIDATES: usize = 32;
const MISSES_BEFORE_QUIET: u32 = 4;
const QUIET_CYCLES: u32 = 8;
/// Token IDs under 2^20 (1,048,576; Qwen vocabularies are ~250K) pack cleanly
/// into one 64-bit 3-gram key.
const TRIGRAM_KEY_BITS: u32 = 20;
const MAXIMUM_PACKABLE_TOKEN_ID: u32 = (1 << TRIGRAM_KEY_BITS) - 1;

/// Suffix-matching draft proposer over one request's prompt and committed reply
/// tokens.
#[derive(Debug)]
pub(in crate::qwen3_5_text) struct ContextCopyProposer {
    wide_window_enabled: bool,
    token_history: Vec<u32>,
    /// Sorted `(trigram_key, end_index)` pairs for the initial prompt, enabling
    /// O(log N) range lookup without hash-table overhead on long prompts.
    sorted_prompt_trigrams: Vec<(u64, u32)>,
    /// Incremental 3-gram index for reply tokens committed after prompt indexing.
    recent_reply_trigrams: HashMap<u64, Vec<usize>>,
    consecutive_zero_accept_rounds: u32,
    remaining_quiet_rounds: u32,
    previous_round_accepted_whole: bool,
}

impl ContextCopyProposer {
    /// Builds an index over `prompt_token_ids`. When `wide_window_enabled` is
    /// true (resident target supporting 16-row verification), consecutive
    /// verbatim full-accept runs widen from 7 to 15 proposed tokens.
    #[must_use]
    pub(in crate::qwen3_5_text) fn from_prompt(
        prompt_token_ids: &[u32],
        wide_window_enabled: bool,
    ) -> Self {
        let mut sorted_prompt_trigrams = if prompt_token_ids.len() >= 3 {
            let mut entries = Vec::with_capacity(prompt_token_ids.len() - 2);
            for end_index in 2..prompt_token_ids.len() {
                if let Some(key) = pack_trigram(
                    prompt_token_ids[end_index - 2],
                    prompt_token_ids[end_index - 1],
                    prompt_token_ids[end_index],
                ) {
                    entries.push((key, end_index as u32));
                }
            }
            // Stable sort preserves ascending position order within each key so
            // scanning from the right yields the most recent occurrences first.
            entries.sort_by_key(|(key, _)| *key);
            entries
        } else {
            Vec::new()
        };
        sorted_prompt_trigrams.shrink_to_fit();
        Self {
            wide_window_enabled,
            token_history: prompt_token_ids.to_vec(),
            sorted_prompt_trigrams,
            recent_reply_trigrams: HashMap::new(),
            consecutive_zero_accept_rounds: 0,
            remaining_quiet_rounds: 0,
            previous_round_accepted_whole: false,
        }
    }

    /// Appends newly committed reply tokens to the searchable history.
    pub(in crate::qwen3_5_text) fn extend_committed(&mut self, committed_token_ids: &[u32]) {
        for &token_id in committed_token_ids {
            self.token_history.push(token_id);
            let end_index = self.token_history.len() - 1;
            if end_index >= 2
                && let Some(key) = pack_trigram(
                    self.token_history[end_index - 2],
                    self.token_history[end_index - 1],
                    token_id,
                )
            {
                self.recent_reply_trigrams
                    .entry(key)
                    .or_default()
                    .push(end_index);
            }
        }
    }

    /// Proposes up to `token_limit` draft tokens following the longest earlier
    /// match of the history tail, or returns an empty vector when no match
    /// meets the minimum threshold or the proposer is in its quiet cooldown.
    pub(in crate::qwen3_5_text) fn propose(&mut self, token_limit: usize) -> Vec<u32> {
        if self.remaining_quiet_rounds > 0 {
            self.remaining_quiet_rounds -= 1;
            return Vec::new();
        }
        let history_length = self.token_history.len();
        if token_limit < MINIMUM_COPY_TOKENS || history_length <= MINIMUM_ENTER_MATCH_LENGTH {
            return Vec::new();
        }
        let tail_index = history_length - 1;
        let Some(tail_key) = pack_trigram(
            self.token_history[tail_index - 2],
            self.token_history[tail_index - 1],
            self.token_history[tail_index],
        ) else {
            return Vec::new();
        };
        let Some((best_end_index, best_match_length)) =
            self.find_longest_backward_match(tail_key, tail_index)
        else {
            return Vec::new();
        };
        let is_verbatim_wide = self.wide_window_enabled
            && self.previous_round_accepted_whole
            && best_match_length >= MAXIMUM_MATCH_LENGTH;
        let desired_count = if is_verbatim_wide {
            token_limit.min(MAXIMUM_WIDE_COPY_TOKENS)
        } else {
            token_limit.min(NARROW_COPY_TOKENS)
        };
        let copy_start = best_end_index + 1;
        let copy_end = (copy_start + desired_count).min(history_length);
        let copied = &self.token_history[copy_start..copy_end];
        if copied.len() < MINIMUM_COPY_TOKENS {
            return Vec::new();
        }
        copied.to_vec()
    }

    /// Records verification outcome for a context-copy round so full accepts
    /// unlock the 15-token wide window and repeated misses trigger quiet pause.
    pub(in crate::qwen3_5_text) fn observe_round(
        &mut self,
        accepted_draft_count: usize,
        proposed_draft_count: usize,
    ) {
        self.previous_round_accepted_whole =
            proposed_draft_count > 0 && accepted_draft_count == proposed_draft_count;
        if accepted_draft_count > 0 {
            self.consecutive_zero_accept_rounds = 0;
            return;
        }
        self.consecutive_zero_accept_rounds += 1;
        if self.consecutive_zero_accept_rounds >= MISSES_BEFORE_QUIET {
            self.consecutive_zero_accept_rounds = 0;
            self.remaining_quiet_rounds = QUIET_CYCLES;
        }
    }

    fn find_longest_backward_match(
        &self,
        tail_key: u64,
        tail_index: usize,
    ) -> Option<(usize, usize)> {
        let mut best_match: Option<(usize, usize)> = None;
        let mut inspected_candidates = 0usize;
        if let Some(recent_positions) = self.recent_reply_trigrams.get(&tail_key) {
            for &candidate_end in recent_positions.iter().rev() {
                if inspected_candidates >= MAXIMUM_CANDIDATES {
                    break;
                }
                if self.consider_candidate(
                    candidate_end,
                    tail_index,
                    &mut inspected_candidates,
                    &mut best_match,
                ) {
                    return best_match;
                }
            }
        }
        if inspected_candidates < MAXIMUM_CANDIDATES {
            let remaining = MAXIMUM_CANDIDATES - inspected_candidates;
            let range_end = self
                .sorted_prompt_trigrams
                .partition_point(|(key, _)| *key <= tail_key);
            let range_start = self
                .sorted_prompt_trigrams
                .partition_point(|(key, _)| *key < tail_key);
            let scan_start = range_start.max(range_end.saturating_sub(remaining));
            for &(_, candidate_end_u32) in self.sorted_prompt_trigrams[scan_start..range_end]
                .iter()
                .rev()
            {
                if self.consider_candidate(
                    candidate_end_u32 as usize,
                    tail_index,
                    &mut inspected_candidates,
                    &mut best_match,
                ) {
                    return best_match;
                }
            }
        }
        best_match.filter(|&(_, length)| length >= MINIMUM_ENTER_MATCH_LENGTH)
    }

    fn consider_candidate(
        &self,
        candidate_end: usize,
        tail_index: usize,
        inspected_candidates: &mut usize,
        best_match: &mut Option<(usize, usize)>,
    ) -> bool {
        if candidate_end >= tail_index {
            return false;
        }
        *inspected_candidates += 1;
        let match_length = self.backward_match_length(candidate_end, tail_index);
        if best_match.is_none_or(|(_, best_len)| match_length > best_len) {
            *best_match = Some((candidate_end, match_length));
        }
        match_length == MAXIMUM_MATCH_LENGTH
    }

    fn backward_match_length(&self, candidate_end: usize, tail_index: usize) -> usize {
        let mut length = 3;
        let max_length = MAXIMUM_MATCH_LENGTH.min(candidate_end + 1);
        while length < max_length
            && self.token_history[candidate_end - length]
                == self.token_history[tail_index - length]
        {
            length += 1;
        }
        length
    }
}

fn pack_trigram(first: u32, second: u32, third: u32) -> Option<u64> {
    if first > MAXIMUM_PACKABLE_TOKEN_ID
        || second > MAXIMUM_PACKABLE_TOKEN_ID
        || third > MAXIMUM_PACKABLE_TOKEN_ID
    {
        return None;
    }
    Some(
        (u64::from(first) << (2 * TRIGRAM_KEY_BITS))
            | (u64::from(second) << TRIGRAM_KEY_BITS)
            | u64::from(third),
    )
}

#[cfg(test)]
#[path = "context_copy_proposer_tests.rs"]
mod context_copy_proposer_tests;
