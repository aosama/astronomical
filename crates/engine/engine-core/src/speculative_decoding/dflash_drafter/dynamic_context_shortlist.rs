//! Dynamic per-session context vocabulary ring paired with a static high-frequency
//! draft shortlist (issue #3172).
//!
//! Static draft vocabularies cover the vast majority of common code and prose
//! tokens (~37K–49K rows, ~15–20% of a 248K vocabulary), while mid-conversation
//! identifiers, file paths, and domain symbols appear in the prompt or
//! target-verified bonus tokens. Keeping a bounded FIFO ring of up to 1,024
//! unlisted tokens lets DFlash2 avoid scoring the full output head without
//! losing acceptance on session-specific vocabulary.

use std::collections::HashSet;
use std::sync::Arc;

/// Maximum number of unlisted session tokens kept alongside the static shortlist.
pub const DEFAULT_DYNAMIC_CONTEXT_RING_CAPACITY: usize = 1_024;
/// Maximum number of unlisted tokens ingested from one prompt so earlier turns
/// retain at least 256 ring slots.
pub const DEFAULT_PROMPT_DYNAMIC_BUDGET: usize = 768;

/// Fast O(1) membership table for a model's static draft vocabulary.
#[derive(Debug)]
pub struct StaticShortlistLookup {
    vocabulary_size: usize,
    is_static_token: Vec<bool>,
}

impl StaticShortlistLookup {
    #[must_use]
    pub fn from_token_ids(vocabulary_size: usize, static_token_ids: &[u32]) -> Self {
        let mut is_static_token = vec![false; vocabulary_size];
        for &token_id in static_token_ids {
            if let Some(slot) = is_static_token.get_mut(token_id as usize) {
                *slot = true;
            }
        }
        Self {
            vocabulary_size,
            is_static_token,
        }
    }

    #[must_use]
    pub fn contains(&self, token_id: u32) -> bool {
        self.is_static_token
            .get(token_id as usize)
            .copied()
            .unwrap_or(false)
    }

    #[must_use]
    pub fn is_valid_token(&self, token_id: u32) -> bool {
        (token_id as usize) < self.vocabulary_size
    }
}

/// Per-request bounded FIFO ring of unlisted tokens seen in the prompt or
/// emitted by full-vocabulary target verification.
#[derive(Debug)]
pub struct DynamicContextShortlist {
    static_lookup: Arc<StaticShortlistLookup>,
    capacity: usize,
    prompt_budget: usize,
    ring_token_ids: Vec<u32>,
    in_ring: HashSet<u32>,
    write_cursor: usize,
    generation: u64,
}

impl DynamicContextShortlist {
    #[must_use]
    pub fn new(static_lookup: Arc<StaticShortlistLookup>) -> Self {
        Self::with_limits(
            static_lookup,
            DEFAULT_DYNAMIC_CONTEXT_RING_CAPACITY,
            DEFAULT_PROMPT_DYNAMIC_BUDGET,
        )
    }

    #[must_use]
    pub fn with_limits(
        static_lookup: Arc<StaticShortlistLookup>,
        capacity: usize,
        prompt_budget: usize,
    ) -> Self {
        let clamped_budget = prompt_budget.min(capacity);
        Self {
            static_lookup,
            capacity,
            prompt_budget: clamped_budget,
            ring_token_ids: Vec::with_capacity(capacity),
            in_ring: HashSet::with_capacity(capacity),
            write_cursor: 0,
            generation: 0,
        }
    }

    /// Scans `prompt_tokens` backward for up to `prompt_budget` distinct
    /// unlisted tokens, then inserts them in forward order so the most recent
    /// prompt symbols remain active without evicting the entire ring.
    pub fn note_prompt(&mut self, prompt_tokens: &[u32]) {
        if self.capacity == 0 || self.prompt_budget == 0 {
            return;
        }
        let mut collected = Vec::with_capacity(self.prompt_budget.min(prompt_tokens.len()));
        let mut seen_in_prompt = HashSet::new();
        for &token_id in prompt_tokens.iter().rev() {
            if collected.len() >= self.prompt_budget {
                break;
            }
            if self.is_eligible_new_token(token_id) && seen_in_prompt.insert(token_id) {
                collected.push(token_id);
            }
        }
        for token_id in collected.into_iter().rev() {
            self.insert_unlisted(token_id);
        }
    }

    /// Records target-committed tokens, inserting any unlisted token into the
    /// FIFO ring. Accepted drafts are already active, so normal rounds insert
    /// at most the single bonus/anchor token.
    pub fn note_committed_tokens(&mut self, committed_tokens: &[u32]) {
        if self.capacity == 0 {
            return;
        }
        for &token_id in committed_tokens {
            if self.is_eligible_new_token(token_id) {
                self.insert_unlisted(token_id);
            }
        }
    }

    #[must_use]
    pub fn dynamic_token_ids(&self) -> &[u32] {
        &self.ring_token_ids
    }

    /// Incremented whenever the ring's contents change so per-session device
    /// memos know when to refresh the dynamic row slice.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    fn is_eligible_new_token(&self, token_id: u32) -> bool {
        self.static_lookup.is_valid_token(token_id)
            && !self.static_lookup.contains(token_id)
            && !self.in_ring.contains(&token_id)
    }

    fn insert_unlisted(&mut self, token_id: u32) {
        if self.ring_token_ids.len() < self.capacity {
            self.ring_token_ids.push(token_id);
            self.write_cursor = self.ring_token_ids.len() % self.capacity;
        } else {
            let evicted = self.ring_token_ids[self.write_cursor];
            self.in_ring.remove(&evicted);
            self.ring_token_ids[self.write_cursor] = token_id;
            self.write_cursor = (self.write_cursor + 1) % self.capacity;
        }
        self.in_ring.insert(token_id);
        self.generation = self.generation.wrapping_add(1);
    }
}
