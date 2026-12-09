//! Lazy cue-triggered JSON-escaped and unified-diff shadow suffix automata.
//!
//! Why shadow suffix automata exist:
//! When a model copies code from the prompt into a JSON tool-call string
//! argument (`\"`, `\n`) or a unified diff (`+ ` / `- ` / ` ` line prefixes),
//! BPE merges shift across escaped characters and line prefixes, breaking raw
//! token-ID suffix lookup even though the underlying text is verbatim.
//!
//! To keep ordinary prose and plain code at zero CPU and zero memory overhead,
//! this module scans only reply tokens past `prompt_token_count` for lightweight
//! byte-level JSON-escape or unified-diff cues. Only after a cue fires does it
//! decode the prompt tail once, apply the text transform, re-encode, and build
//! a compact linear-time Suffix Automaton (`O(N)` build, `O(L)` suffix query).
//! Each shadow view carries an independent silence tracker so false-positive
//! cues pause automatically.

use std::borrow::Cow;
use std::sync::Arc;

use super::shadow_cues::{DiffCueDetector, JsonCueDetector, ShadowSilenceTracker};
pub use super::shadow_cues::{prefix_lines_for_diff, shadow_json_escape};
use super::suffix_index::mix_u64;

/// Sentinel separating independent line-prefixed views (`' '`, `'-'`, `'+'`)
/// inside the unified-diff suffix automaton so continuations never cross views.
const SHADOW_SENTINEL_TOKEN_ID: u32 = u32::MAX;

/// Maximum prompt tail tokens decoded when constructing a lazy shadow view.
const MAXIMUM_SHADOW_PROMPT_TOKENS: usize = 32_768;

/// Trailing prompt tokens inspected once for JSON completion framing (e.g.
/// prompts ending with `"content": "`).
const PROMPT_TAIL_JSON_FRAME_TOKENS: usize = 16;

/// Tokenizer-agnostic codec enabling lazy JSON-escaped and unified-diff shadow
/// suffix automata without coupling `engine-core` to any model family tokenizer.
pub trait ShadowTokenCodec: Send + Sync {
    /// Fast piece lookup for cue scanning (raw UTF-8 or GPT-2 byte-level piece).
    fn token_piece_bytes(&self, token_id: u32) -> Option<Cow<'_, [u8]>>;

    /// Decodes a prompt token slice into raw UTF-8 text (invoked lazily at most
    /// once per request when a JSON or diff cue fires).
    fn decode_tokens(&self, token_ids: &[u32]) -> Option<String>;

    /// Encodes transformed UTF-8 text into token IDs (invoked lazily at most
    /// once per shadow view).
    fn encode_text(&self, text: &str) -> Option<Vec<u32>>;
}

/// Which shadow view produced a match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowKind {
    JsonEscaped,
    UnifiedDiff,
}

/// One continuation proposal produced by a shadow suffix automaton.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadowMatch {
    pub kind: ShadowKind,
    pub match_length: usize,
    pub continuation_tokens: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
struct AutomatonState {
    suffix_link: i32,
    longest_length: i32,
    first_edge_slot: i32,
    rightmost_valid_end: u32,
    has_valid_continuation: bool,
}

impl Default for AutomatonState {
    fn default() -> Self {
        Self {
            suffix_link: -1,
            longest_length: 0,
            first_edge_slot: -1,
            rightmost_valid_end: 0,
            has_valid_continuation: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct AutomatonEdge {
    source_state: i32,
    token_id: u32,
    target_state: i32,
    next_edge_slot: i32,
}

impl Default for AutomatonEdge {
    fn default() -> Self {
        Self {
            source_state: -1,
            token_id: 0,
            target_state: -1,
            next_edge_slot: -1,
        }
    }
}

/// Compact linear-time Suffix Automaton over a transformed token sequence.
#[derive(Debug, Default, Clone)]
pub struct SuffixAutomaton {
    tokens: Vec<u32>,
    states: Vec<AutomatonState>,
    edges: Vec<AutomatonEdge>,
    edge_mask: usize,
}

impl SuffixAutomaton {
    /// Builds a suffix automaton over `tokens` in O(N) time and propagates each
    /// state's rightmost valid continuation position up suffix links.
    #[must_use]
    pub fn build(tokens: Vec<u32>) -> Self {
        if tokens.len() < 2 {
            return Self::default();
        }
        let token_count = tokens.len();
        let edge_capacity = (token_count * 6 + 16).next_power_of_two();
        let mut automaton = Self {
            tokens,
            states: Vec::with_capacity(token_count * 2 + 1),
            edges: vec![AutomatonEdge::default(); edge_capacity],
            edge_mask: edge_capacity - 1,
        };
        automaton.states.push(AutomatonState::default());
        let mut last_state = 0i32;
        for position in 0..token_count {
            last_state = automaton.extend_with_token(last_state, position);
        }
        automaton.propagate_rightmost_continuations(token_count);
        automaton
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty() || self.states.is_empty()
    }

    /// Finds the longest suffix of `history` (up to `maximum_match_length`)
    /// that occurs in this automaton with a non-sentinel continuation token.
    #[must_use]
    pub fn match_suffix(
        &self,
        history: &[u32],
        minimum_match_length: usize,
        maximum_match_length: usize,
    ) -> Option<(usize, usize)> {
        if self.is_empty() || history.is_empty() || maximum_match_length == 0 {
            return None;
        }
        let scan_len = history.len().min(maximum_match_length);
        let mut state = 0i32;
        let mut current_length = 0usize;
        for &token_id in &history[history.len() - scan_len..] {
            (state, current_length) = self.advance_state_for_token(state, current_length, token_id);
        }
        let (valid_state, valid_length) = self.climb_to_valid_continuation(state, current_length);
        if valid_state <= 0 || valid_length < minimum_match_length {
            return None;
        }
        let continuation_start = self.states[valid_state as usize].rightmost_valid_end as usize + 1;
        if continuation_start < self.tokens.len()
            && self.tokens[continuation_start] != SHADOW_SENTINEL_TOKEN_ID
        {
            Some((valid_length, continuation_start))
        } else {
            None
        }
    }

    fn advance_state_for_token(
        &self,
        mut state: i32,
        mut current_length: usize,
        token_id: u32,
    ) -> (i32, usize) {
        while state >= 0 {
            let next_state = self.find_edge(state, token_id);
            if next_state >= 0 {
                return (next_state, current_length + 1);
            }
            state = self.states[state as usize].suffix_link;
            current_length = self.state_length(state);
        }
        (0, 0)
    }

    fn climb_to_valid_continuation(
        &self,
        mut state: i32,
        mut current_length: usize,
    ) -> (i32, usize) {
        while state > 0 && !self.states[state as usize].has_valid_continuation {
            state = self.states[state as usize].suffix_link;
            current_length = self.state_length(state);
        }
        (state, current_length)
    }

    fn state_length(&self, state: i32) -> usize {
        if state >= 0 {
            self.states[state as usize].longest_length as usize
        } else {
            0
        }
    }

    #[must_use]
    pub fn emit_continuation(&self, continuation_start: usize, maximum_tokens: usize) -> Vec<u32> {
        let mut emitted = Vec::with_capacity(maximum_tokens);
        let mut position = continuation_start;
        while position < self.tokens.len() && emitted.len() < maximum_tokens {
            let token_id = self.tokens[position];
            if token_id == SHADOW_SENTINEL_TOKEN_ID {
                break;
            }
            emitted.push(token_id);
            position += 1;
        }
        emitted
    }

    fn extend_with_token(&mut self, last_state: i32, position: usize) -> i32 {
        let token_id = self.tokens[position];
        let current_state = self.states.len() as i32;
        let has_valid = position + 1 < self.tokens.len()
            && self.tokens[position + 1] != SHADOW_SENTINEL_TOKEN_ID;
        self.states.push(AutomatonState {
            suffix_link: -1,
            longest_length: self.states[last_state as usize].longest_length + 1,
            first_edge_slot: -1,
            rightmost_valid_end: if has_valid { position as u32 } else { 0 },
            has_valid_continuation: has_valid,
        });

        let mut cursor_state = last_state;
        while cursor_state >= 0 && self.find_edge(cursor_state, token_id) < 0 {
            self.set_edge(cursor_state, token_id, current_state);
            cursor_state = self.states[cursor_state as usize].suffix_link;
        }
        if cursor_state < 0 {
            self.states[current_state as usize].suffix_link = 0;
            return current_state;
        }
        let existing_target = self.find_edge(cursor_state, token_id);
        let expected_length = self.states[cursor_state as usize].longest_length + 1;
        if self.states[existing_target as usize].longest_length == expected_length {
            self.states[current_state as usize].suffix_link = existing_target;
            return current_state;
        }
        let clone_state = self.clone_state(existing_target, expected_length);
        while cursor_state >= 0 && self.find_edge(cursor_state, token_id) == existing_target {
            self.set_edge(cursor_state, token_id, clone_state);
            cursor_state = self.states[cursor_state as usize].suffix_link;
        }
        self.states[existing_target as usize].suffix_link = clone_state;
        self.states[current_state as usize].suffix_link = clone_state;
        current_state
    }

    fn clone_state(&mut self, existing_target: i32, clone_length: i32) -> i32 {
        let clone_state = self.states.len() as i32;
        let original_link = self.states[existing_target as usize].suffix_link;
        let mut edge_slot = self.states[existing_target as usize].first_edge_slot;
        self.states.push(AutomatonState {
            suffix_link: original_link,
            longest_length: clone_length,
            first_edge_slot: -1,
            rightmost_valid_end: 0,
            has_valid_continuation: false,
        });
        while edge_slot >= 0 {
            let edge = self.edges[edge_slot as usize];
            self.set_edge(clone_state, edge.token_id, edge.target_state);
            edge_slot = edge.next_edge_slot;
        }
        clone_state
    }

    fn propagate_rightmost_continuations(&mut self, token_count: usize) {
        let mut length_counts = vec![0usize; token_count + 1];
        for state in &self.states {
            length_counts[state.longest_length as usize] += 1;
        }
        for length in 1..=token_count {
            length_counts[length] += length_counts[length - 1];
        }
        let mut sorted_states = vec![0usize; self.states.len()];
        for state_index in (0..self.states.len()).rev() {
            let length = self.states[state_index].longest_length as usize;
            length_counts[length] -= 1;
            sorted_states[length_counts[length]] = state_index;
        }
        for &state_index in sorted_states.iter().rev() {
            let child = self.states[state_index];
            if child.has_valid_continuation && child.suffix_link >= 0 {
                let parent = &mut self.states[child.suffix_link as usize];
                if !parent.has_valid_continuation
                    || child.rightmost_valid_end > parent.rightmost_valid_end
                {
                    parent.rightmost_valid_end = child.rightmost_valid_end;
                    parent.has_valid_continuation = true;
                }
            }
        }
    }

    fn find_edge(&self, source_state: i32, token_id: u32) -> i32 {
        let key = edge_hash_key(source_state, token_id);
        let mut slot = (mix_u64(key) as usize) & self.edge_mask;
        while self.edges[slot].source_state >= 0 {
            let edge = self.edges[slot];
            if edge.source_state == source_state && edge.token_id == token_id {
                return edge.target_state;
            }
            slot = (slot + 1) & self.edge_mask;
        }
        -1
    }

    fn set_edge(&mut self, source_state: i32, token_id: u32, target_state: i32) {
        let key = edge_hash_key(source_state, token_id);
        let mut slot = (mix_u64(key) as usize) & self.edge_mask;
        while self.edges[slot].source_state >= 0 {
            if self.edges[slot].source_state == source_state
                && self.edges[slot].token_id == token_id
            {
                self.edges[slot].target_state = target_state;
                return;
            }
            slot = (slot + 1) & self.edge_mask;
        }
        self.edges[slot] = AutomatonEdge {
            source_state,
            token_id,
            target_state,
            next_edge_slot: self.states[source_state as usize].first_edge_slot,
        };
        self.states[source_state as usize].first_edge_slot = slot as i32;
    }
}

fn edge_hash_key(source_state: i32, token_id: u32) -> u64 {
    (u64::from(source_state as u32) << 32) | u64::from(token_id)
}

/// Coordinates lazy JSON-escaped and unified-diff shadow suffix automata for
/// one request.
pub struct ShadowCoordinator {
    codec: Arc<dyn ShadowTokenCodec>,
    prompt_token_count: usize,
    scanned_reply_tokens: usize,
    prompt_tail_checked: bool,
    json_cue: JsonCueDetector,
    diff_cue: DiffCueDetector,
    json_built: bool,
    diff_built: bool,
    json_automaton: SuffixAutomaton,
    diff_automaton: SuffixAutomaton,
    json_silence: ShadowSilenceTracker,
    diff_silence: ShadowSilenceTracker,
    prompt_decoded: bool,
    decoded_prompt_text: String,
}

impl std::fmt::Debug for ShadowCoordinator {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ShadowCoordinator")
            .field("prompt_token_count", &self.prompt_token_count)
            .field("json_triggered", &self.json_cue.triggered)
            .field("diff_triggered", &self.diff_cue.triggered)
            .field("json_built", &self.json_built)
            .field("diff_built", &self.diff_built)
            .finish_non_exhaustive()
    }
}

impl ShadowCoordinator {
    #[must_use]
    pub fn new(codec: Arc<dyn ShadowTokenCodec>, prompt_token_count: usize) -> Self {
        Self {
            codec,
            prompt_token_count,
            scanned_reply_tokens: prompt_token_count,
            prompt_tail_checked: false,
            json_cue: JsonCueDetector::default(),
            diff_cue: DiffCueDetector::default(),
            json_built: false,
            diff_built: false,
            json_automaton: SuffixAutomaton::default(),
            diff_automaton: SuffixAutomaton::default(),
            json_silence: ShadowSilenceTracker::default(),
            diff_silence: ShadowSilenceTracker::default(),
            prompt_decoded: false,
            decoded_prompt_text: String::new(),
        }
    }

    pub fn observe(&mut self, kind: ShadowKind, proposed_count: usize, accepted_count: usize) {
        match kind {
            ShadowKind::JsonEscaped => self.json_silence.observe(proposed_count, accepted_count),
            ShadowKind::UnifiedDiff => self.diff_silence.observe(proposed_count, accepted_count),
        }
    }

    /// Scans newly committed reply tokens (plus any speculative tail beyond
    /// `committed_len` using temporary detector copies), lazily builds triggered
    /// shadow automata, and returns the longest shadow continuation match.
    pub fn propose(
        &mut self,
        full_history: &[u32],
        committed_len: usize,
        minimum_match_length: usize,
        maximum_match_length: usize,
        maximum_tokens: usize,
    ) -> Option<ShadowMatch> {
        if maximum_tokens == 0
            || self.prompt_token_count == 0
            || full_history.len() <= self.prompt_token_count
        {
            return None;
        }
        self.scan_prompt_tail_once(full_history);
        self.advance_committed_cues(full_history, committed_len);
        let (want_json, want_diff) = self.probe_speculative_cues(full_history, committed_len);
        let (kind, match_length, continuation_start) = self.best_triggered_shadow_match(
            full_history,
            want_json,
            want_diff,
            minimum_match_length,
            maximum_match_length,
        )?;
        let automaton = match kind {
            ShadowKind::JsonEscaped => &self.json_automaton,
            ShadowKind::UnifiedDiff => &self.diff_automaton,
        };
        let continuation_tokens = automaton.emit_continuation(continuation_start, maximum_tokens);
        if continuation_tokens.is_empty() {
            return None;
        }
        Some(ShadowMatch {
            kind,
            match_length,
            continuation_tokens,
        })
    }

    fn best_triggered_shadow_match(
        &mut self,
        full_history: &[u32],
        want_json: bool,
        want_diff: bool,
        minimum_match_length: usize,
        maximum_match_length: usize,
    ) -> Option<(ShadowKind, usize, usize)> {
        let mut best: Option<(ShadowKind, usize, usize)> = None;
        if want_json && !self.json_silence.check_and_tick() {
            self.ensure_json_automaton_built(full_history);
            if let Some((match_len, cont_pos)) = self.json_automaton.match_suffix(
                full_history,
                minimum_match_length,
                maximum_match_length,
            ) {
                best = Some((ShadowKind::JsonEscaped, match_len, cont_pos));
            }
        }
        if want_diff && !self.diff_silence.check_and_tick() {
            self.ensure_diff_automaton_built(full_history);
            if let Some((match_len, cont_pos)) = self.diff_automaton.match_suffix(
                full_history,
                minimum_match_length,
                maximum_match_length,
            ) && best.is_none_or(|(_, best_len, _)| match_len > best_len)
            {
                best = Some((ShadowKind::UnifiedDiff, match_len, cont_pos));
            }
        }
        best
    }

    fn scan_prompt_tail_once(&mut self, full_history: &[u32]) {
        if self.prompt_tail_checked {
            return;
        }
        self.prompt_tail_checked = true;
        let prompt_end = self.prompt_token_count.min(full_history.len());
        let tail_start = prompt_end.saturating_sub(PROMPT_TAIL_JSON_FRAME_TOKENS);
        for &token_id in &full_history[tail_start..prompt_end] {
            if self.json_cue.saw_json_structure {
                break;
            }
            if let Some(piece) = self.codec.token_piece_bytes(token_id) {
                self.json_cue.feed_piece(&piece, true);
            }
        }
    }

    fn advance_committed_cues(&mut self, full_history: &[u32], committed_len: usize) {
        let scan_end = committed_len.min(full_history.len());
        while self.scanned_reply_tokens < scan_end {
            let token_id = full_history[self.scanned_reply_tokens];
            scan_token_cues(
                self.codec.as_ref(),
                token_id,
                &mut self.json_cue,
                &mut self.diff_cue,
            );
            self.scanned_reply_tokens += 1;
        }
    }

    fn probe_speculative_cues(&self, full_history: &[u32], committed_len: usize) -> (bool, bool) {
        let mut json_probe = self.json_cue;
        let mut diff_probe = self.diff_cue;
        if full_history.len() > committed_len && (!json_probe.triggered || !diff_probe.triggered) {
            let probe_start = committed_len.max(self.prompt_token_count);
            for &token_id in &full_history[probe_start..] {
                scan_token_cues(
                    self.codec.as_ref(),
                    token_id,
                    &mut json_probe,
                    &mut diff_probe,
                );
                if json_probe.triggered && diff_probe.triggered {
                    break;
                }
            }
        }
        (json_probe.triggered, diff_probe.triggered)
    }

    fn ensure_prompt_decoded(&mut self, full_history: &[u32]) -> bool {
        if self.prompt_decoded {
            return !self.decoded_prompt_text.is_empty();
        }
        self.prompt_decoded = true;
        let available = self.prompt_token_count.min(full_history.len());
        let decode_start = available.saturating_sub(MAXIMUM_SHADOW_PROMPT_TOKENS);
        if let Some(decoded) = self
            .codec
            .decode_tokens(&full_history[decode_start..available])
        {
            self.decoded_prompt_text = decoded;
        }
        !self.decoded_prompt_text.is_empty()
    }

    fn ensure_json_automaton_built(&mut self, full_history: &[u32]) {
        if self.json_built {
            return;
        }
        self.json_built = true;
        if !self.ensure_prompt_decoded(full_history) {
            return;
        }
        let escaped_prompt = shadow_json_escape(&self.decoded_prompt_text);
        if escaped_prompt.len() == self.decoded_prompt_text.len() {
            // Nothing changed under JSON escaping, so raw suffix lookup already
            // covers every copy from this prompt.
            return;
        }
        if let Some(encoded_tokens) = self.codec.encode_text(&escaped_prompt)
            && encoded_tokens.len() >= 2
        {
            self.json_automaton = SuffixAutomaton::build(encoded_tokens);
        }
    }

    fn ensure_diff_automaton_built(&mut self, full_history: &[u32]) {
        if self.diff_built {
            return;
        }
        self.diff_built = true;
        if !self.ensure_prompt_decoded(full_history) {
            return;
        }
        let mut combined_tokens = Vec::new();
        for line_prefix in [' ', '-', '+'] {
            let prefixed_view = prefix_lines_for_diff(&self.decoded_prompt_text, line_prefix);
            if prefixed_view.is_empty() {
                continue;
            }
            if let Some(encoded_view) = self.codec.encode_text(&prefixed_view)
                && !encoded_view.is_empty()
            {
                if !combined_tokens.is_empty() {
                    combined_tokens.push(SHADOW_SENTINEL_TOKEN_ID);
                }
                combined_tokens.extend_from_slice(&encoded_view);
            }
        }
        if combined_tokens.len() >= 2 {
            self.diff_automaton = SuffixAutomaton::build(combined_tokens);
        }
    }
}

fn scan_token_cues(
    codec: &dyn ShadowTokenCodec,
    token_id: u32,
    json_cue: &mut JsonCueDetector,
    diff_cue: &mut DiffCueDetector,
) {
    if json_cue.triggered && diff_cue.triggered {
        return;
    }
    if let Some(piece) = codec.token_piece_bytes(token_id) {
        if !json_cue.triggered {
            json_cue.feed_piece(&piece, false);
        }
        if !diff_cue.triggered {
            diff_cue.feed_piece(&piece);
        }
    }
}
