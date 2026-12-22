//! Edit-realigned context-copy continuation after short in-place edits.
//!
//! When a model edits a code file, structured record, or canvas document in
//! place, it copies long stretches verbatim punctuated by small substitutions,
//! insertions, or deletions. Without realignment, every single-token edit drops
//! the raw suffix match length to zero and blinds context-copy until 10–12 new
//! consecutive tokens match.
//!
//! This module retains an anchor from the most recent high-confidence raw
//! verbatim copy (`>= 12` tokens) and, within a tight post-anchor edit window,
//! looks for a strictly unambiguous re-synchronization (`>= 2` consecutive
//! matching tokens) inside a bounded forward source slice strictly before the
//! edit. Carried match lengths are capped below the `>= 24` verbatim bucket so
//! `DraftPolicy` grades realigned proposals conservatively, and realignment
//! maintains an independent miss-backoff counter so diverging prose never
//! penalizes the primary raw suffix proposer.

/// Minimum verified raw verbatim match length required to record a copy anchor.
pub const MINIMUM_ANCHOR_MATCH_LENGTH: usize = 12;

/// Minimum consecutive post-edit matching tokens required to confirm realignment.
pub const MINIMUM_REALIGN_CONFIRMATION_TOKENS: usize = 2;

/// Maximum unmatched edit tokens emitted past the anchor before realignment
/// declines; once realignment begins matching, accepted post-edit tokens may
/// extend total gap up to `MAXIMUM_EDIT_GAP_TOKENS + MINIMUM_ANCHOR_MATCH_LENGTH`
/// until ordinary raw matching reaches 12 tokens and refreshes the anchor.
pub const MAXIMUM_EDIT_GAP_TOKENS: usize = 16;

/// Maximum source tokens skipped past the anchor (covers deleted lines/clauses).
pub const MAXIMUM_SOURCE_SKIP_TOKENS: usize = 24;

/// Upper cap on carried match length for realigned proposals: keeps them in
/// `DraftPolicy`'s `12..24` bucket and prevents premature wide-window expansion
/// until raw verbatim matching naturally regains lock.
pub const MAXIMUM_REALIGNED_EFFECTIVE_MATCH_LENGTH: usize = 23;

/// Consecutive zero-accept realigned rounds before realignment pauses.
pub const REALIGN_MISSES_BEFORE_QUIET: u32 = 2;

/// Standalone proposal attempts skipped while realignment is paused.
pub const REALIGN_QUIET_ROUNDS: u32 = 8;

/// Verified verbatim copy position from which short post-edit realignment scans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyAnchor {
    /// End index of the matched source span in history (`< target_end_position`).
    pub source_end_position: usize,
    /// End index of the matched target span in history.
    pub target_end_position: usize,
    /// Verified consecutive raw match length at the anchor.
    pub match_length: usize,
}

/// Unambiguous post-edit re-synchronization found by [`EditRealigner`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RealignedSuffixMatch {
    /// Continuation tokens immediately following `source_end_position`.
    pub continuation_tokens: Vec<u32>,
    /// Conservative carried match length (`12..=23`) for admission and policy.
    pub effective_match_length: usize,
    /// Source end index in committed history where the tail re-synchronized.
    pub source_end_position: usize,
}

/// Stateful post-edit realignment tracker paired with an indexed suffix proposer.
#[derive(Debug, Clone, Default)]
pub struct EditRealigner {
    anchor: Option<CopyAnchor>,
    consecutive_misses: u32,
    remaining_quiet_rounds: u32,
}

impl EditRealigner {
    /// Creates an empty realigner with no active copy anchor.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            anchor: None,
            consecutive_misses: 0,
            remaining_quiet_rounds: 0,
        }
    }

    /// Returns the currently active verbatim copy anchor, if any.
    #[must_use]
    pub const fn anchor(&self) -> Option<CopyAnchor> {
        self.anchor
    }

    /// Records or refreshes the verbatim anchor after a confident raw match.
    pub fn record_anchor(
        &mut self,
        source_end_position: usize,
        target_end_position: usize,
        match_length: usize,
    ) {
        if match_length < MINIMUM_ANCHOR_MATCH_LENGTH || source_end_position >= target_end_position
        {
            return;
        }
        self.anchor = Some(CopyAnchor {
            source_end_position,
            target_end_position,
            match_length,
        });
        self.consecutive_misses = 0;
    }

    /// Attempts to re-synchronize the tail of `committed_history` (optionally
    /// extended by `speculative_tail`) against a bounded source window past the
    /// active [`CopyAnchor`].
    pub fn propose(
        &mut self,
        committed_history: &[u32],
        speculative_tail: &[u32],
        maximum_tokens: usize,
        maximum_match_length: usize,
    ) -> Option<RealignedSuffixMatch> {
        if maximum_tokens == 0 || committed_history.len() < MINIMUM_ANCHOR_MATCH_LENGTH {
            return None;
        }
        if self.remaining_quiet_rounds > 0 {
            if speculative_tail.is_empty() {
                self.remaining_quiet_rounds -= 1;
            }
            return None;
        }
        let anchor = self.anchor?;
        let total_query_length = committed_history
            .len()
            .checked_add(speculative_tail.len())?;
        let query_end = total_query_length.checked_sub(1)?;
        let edit_gap = query_end.checked_sub(anchor.target_end_position)?;
        if edit_gap == 0 {
            return None;
        }
        let maximum_tracked_gap = MAXIMUM_EDIT_GAP_TOKENS + MINIMUM_ANCHOR_MATCH_LENGTH;
        if edit_gap > maximum_tracked_gap {
            if speculative_tail.is_empty() {
                self.anchor = None;
            }
            return None;
        }
        let outcome = find_unambiguous_realignment(
            committed_history,
            speculative_tail,
            anchor,
            edit_gap,
            maximum_tokens,
            maximum_match_length,
        );
        let minimum_expiry_gap = MAXIMUM_EDIT_GAP_TOKENS + MINIMUM_REALIGN_CONFIRMATION_TOKENS;
        if outcome.is_none() && edit_gap >= minimum_expiry_gap && speculative_tail.is_empty() {
            self.anchor = None;
        }
        outcome
    }

    /// Grades one realigned proposal independently of the primary raw proposer.
    pub fn observe_outcome(&mut self, proposed_count: usize, accepted_count: usize) {
        if proposed_count == 0 {
            return;
        }
        if accepted_count > 0 {
            self.consecutive_misses = 0;
            return;
        }
        self.consecutive_misses += 1;
        if self.consecutive_misses >= REALIGN_MISSES_BEFORE_QUIET {
            self.consecutive_misses = 0;
            self.remaining_quiet_rounds = REALIGN_QUIET_ROUNDS;
            self.anchor = None;
        }
    }
}

fn find_unambiguous_realignment(
    committed_history: &[u32],
    speculative_tail: &[u32],
    anchor: CopyAnchor,
    edit_gap: usize,
    maximum_tokens: usize,
    maximum_match_length: usize,
) -> Option<RealignedSuffixMatch> {
    let search_start = anchor
        .source_end_position
        .saturating_add(MINIMUM_REALIGN_CONFIRMATION_TOKENS - 1);
    // Keep candidates strictly before the anchor's target position so the
    // realigned match and its continuation never overlap the edited region.
    let maximum_source_end_position = anchor.target_end_position.checked_sub(1)?;
    let search_end = anchor
        .source_end_position
        .saturating_add(edit_gap)
        .saturating_add(MAXIMUM_SOURCE_SKIP_TOKENS)
        .min(maximum_source_end_position);
    if search_start > search_end {
        return None;
    }

    let mut best_source_end = 0usize;
    let mut best_matched_run = 0usize;
    let mut best_match_count = 0usize;
    for candidate_source_end in search_start..=search_end {
        let matched_run = post_edit_backward_match_length(
            committed_history,
            speculative_tail,
            candidate_source_end,
            anchor.source_end_position,
            edit_gap,
        );
        if matched_run < MINIMUM_REALIGN_CONFIRMATION_TOKENS
            || edit_gap.saturating_sub(matched_run) > MAXIMUM_EDIT_GAP_TOKENS
        {
            continue;
        }
        if matched_run > best_matched_run {
            best_matched_run = matched_run;
            best_source_end = candidate_source_end;
            best_match_count = 1;
        } else if matched_run == best_matched_run {
            best_match_count += 1;
        }
    }

    if best_match_count != 1 {
        return None;
    }
    let copy_start = best_source_end + 1;
    let copy_end = copy_start
        .saturating_add(maximum_tokens)
        .min(anchor.target_end_position)
        .min(committed_history.len());
    if copy_start >= copy_end {
        return None;
    }
    let carried_match_length = MINIMUM_ANCHOR_MATCH_LENGTH
        .saturating_add(best_matched_run.saturating_sub(MINIMUM_REALIGN_CONFIRMATION_TOKENS))
        .min(MAXIMUM_REALIGNED_EFFECTIVE_MATCH_LENGTH)
        .min(maximum_match_length);
    Some(RealignedSuffixMatch {
        continuation_tokens: committed_history[copy_start..copy_end].to_vec(),
        effective_match_length: carried_match_length,
        source_end_position: best_source_end,
    })
}

fn post_edit_backward_match_length(
    committed_history: &[u32],
    speculative_tail: &[u32],
    candidate_source_end: usize,
    anchor_source_end: usize,
    edit_gap: usize,
) -> usize {
    let total_query_length = committed_history.len() + speculative_tail.len();
    let maximum_comparison_span = edit_gap
        .min(candidate_source_end.saturating_sub(anchor_source_end) + 1)
        .min(candidate_source_end + 1);
    let mut matched_token_count = 0usize;
    while matched_token_count < maximum_comparison_span {
        let query_index = total_query_length - 1 - matched_token_count;
        let query_token = virtual_query_token(committed_history, speculative_tail, query_index);
        if committed_history[candidate_source_end - matched_token_count] != query_token {
            break;
        }
        matched_token_count += 1;
    }
    matched_token_count
}

fn virtual_query_token(
    committed_history: &[u32],
    speculative_tail: &[u32],
    query_index: usize,
) -> u32 {
    if query_index < committed_history.len() {
        committed_history[query_index]
    } else {
        speculative_tail[query_index - committed_history.len()]
    }
}
