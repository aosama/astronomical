//! Bounded multi-slot pool of retained live `astro_decoder_state_cache`
//! sessions with long-conversation slot-0 protection (#3093).
//!
//! When `>= 2` slots are admitted and slot 0 holds a recently active
//! conversation with `>= 2,048` committed tokens, non-continuing short helper
//! or title requests (`< 2,048` tokens) route into secondary LRU slots without
//! touching or evicting slot 0.

use engine_core::astro_ssd_prompt_cache::block_causal_input::AstroSsdPromptCacheBlockCausalInput;
use ipc_protocol::WorkerInMemoryPrefixAdoptionOutcome;
use memory_policy::parallel_slots::{
    LONG_CONVERSATION_PROTECTION_THRESHOLD_TOKENS, MAXIMUM_PARALLEL_SLOTS, MINIMUM_PARALLEL_SLOTS,
};

use super::retained_live_session::{LiveTurnCheckpointKind, RetainedLiveTurnSession};

/// Result of adopting a matching session out of [`RetainedLiveTurnSessionPool`].
pub struct AdoptedPooledTurnSession {
    pub session: RetainedLiveTurnSession,
    pub checkpoint_kind: LiveTurnCheckpointKind,
    pub checkpoint_index: usize,
    pub adopted_tokens: usize,
    /// `true` when the adopted session came from protected slot 0.
    pub was_slot_zero: bool,
}

/// Pure, MLX-free routing policy shared by both production session pools and
/// GPU-free unit tests.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RetainedSlotPlacement {
    /// Store in slot 0 (demoting any previous slot 0 to secondary when capacity >= 2).
    SlotZero,
    /// Store in a secondary LRU slot, keeping protected slot 0 untouched.
    SecondaryPreservingSlotZero,
}

/// Decides whether a newly completed session should take slot 0 or a secondary
/// LRU slot so short side requests never evict a protected long conversation.
#[must_use]
pub const fn decide_retained_slot_placement(
    pool_capacity: usize,
    slot_zero_committed_tokens: Option<usize>,
    incoming_committed_tokens: usize,
) -> RetainedSlotPlacement {
    let slot_zero_is_protected = pool_capacity >= 2
        && match slot_zero_committed_tokens {
            Some(tokens) => tokens >= LONG_CONVERSATION_PROTECTION_THRESHOLD_TOKENS,
            None => false,
        };
    if slot_zero_is_protected
        && incoming_committed_tokens < LONG_CONVERSATION_PROTECTION_THRESHOLD_TOKENS
    {
        RetainedSlotPlacement::SecondaryPreservingSlotZero
    } else {
        RetainedSlotPlacement::SlotZero
    }
}

/// Bounded pool (`1..=8` slots) of idle retained live turn sessions.
pub struct RetainedLiveTurnSessionPool {
    capacity: usize,
    slot_zero: Option<RetainedLiveTurnSession>,
    /// Secondary slots in LRU order: index `0` is oldest, last is newest.
    secondary_slots: Vec<RetainedLiveTurnSession>,
}

impl Default for RetainedLiveTurnSessionPool {
    fn default() -> Self {
        Self::new(usize::from(MINIMUM_PARALLEL_SLOTS))
    }
}

impl RetainedLiveTurnSessionPool {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let clamped_capacity = capacity.clamp(
            usize::from(MINIMUM_PARALLEL_SLOTS),
            usize::from(MAXIMUM_PARALLEL_SLOTS),
        );
        Self {
            capacity: clamped_capacity,
            slot_zero: None,
            secondary_slots: Vec::new(),
        }
    }

    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Resizes the pool capacity (`1..=8`), evicting oldest secondary slots
    /// first. Returns `true` if any retained session was dropped.
    pub fn set_capacity(&mut self, new_capacity: usize) -> bool {
        let clamped = new_capacity.clamp(
            usize::from(MINIMUM_PARALLEL_SLOTS),
            usize::from(MAXIMUM_PARALLEL_SLOTS),
        );
        self.capacity = clamped;
        let max_secondary = clamped.saturating_sub(1);
        let mut dropped_any = false;
        while self.secondary_slots.len() > max_secondary {
            self.secondary_slots.remove(0);
            dropped_any = true;
        }
        dropped_any
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slot_zero.is_none() && self.secondary_slots.is_empty()
    }

    #[must_use]
    pub fn retained_count(&self) -> usize {
        usize::from(self.slot_zero.is_some()) + self.secondary_slots.len()
    }

    #[must_use]
    pub fn total_retained_payload_bytes(&self) -> u64 {
        let slot_zero_bytes = self
            .slot_zero
            .as_ref()
            .map_or(0, |session| session.retained_payload_bytes);
        let secondary_bytes: u64 = self
            .secondary_slots
            .iter()
            .map(|session| session.retained_payload_bytes)
            .fold(0_u64, u64::saturating_add);
        slot_zero_bytes.saturating_add(secondary_bytes)
    }

    /// Returns the committed token count of slot 0 when slot 0 is actively
    /// protected (`capacity >= 2` and `committed_tokens >= 2,048`).
    #[must_use]
    pub fn protected_slot_zero_tokens(&self) -> Option<u32> {
        if self.capacity < 2 {
            return None;
        }
        let tokens = self.slot_zero.as_ref()?.committed_token_ids.len();
        (tokens >= LONG_CONVERSATION_PROTECTION_THRESHOLD_TOKENS)
            .then(|| u32::try_from(tokens).unwrap_or(u32::MAX))
    }

    /// Drops every retained session and returns `true` when at least one was held.
    pub fn clear(&mut self) -> bool {
        let had_any = !self.is_empty();
        self.slot_zero = None;
        self.secondary_slots.clear();
        had_any
    }

    /// Evicts oldest secondary slots first until total retained bytes fit
    /// within `max_total_bytes`; drops slot 0 only if slot 0 alone exceeds it.
    /// Returns `true` when any session was evicted.
    pub fn evict_to_fit_budget(&mut self, max_total_bytes: u64) -> bool {
        let mut evicted_any = false;
        while self.total_retained_payload_bytes() > max_total_bytes
            && !self.secondary_slots.is_empty()
        {
            self.secondary_slots.remove(0);
            evicted_any = true;
        }
        if self.total_retained_payload_bytes() > max_total_bytes && self.slot_zero.is_some() {
            self.slot_zero = None;
            evicted_any = true;
        }
        evicted_any
    }

    /// Evicts idle retained sessions (oldest secondary slots first, then
    /// protected slot 0) until the surviving idle sessions plus an incoming
    /// request's projected `incoming_context_bytes` fit within
    /// `maximum_total_retained_bytes`.
    ///
    /// Short side calls keep protected slot 0 intact when both fit, while an
    /// unmatched long conversation that would duplicate multi-GB KV state
    /// immediately evicts stale slot 0 before `astro_ssd_prompt_cache`
    /// restores its blocks (#3604).
    pub fn evict_to_coexist_with_incoming(
        &mut self,
        incoming_context_bytes: u64,
        maximum_total_retained_bytes: u64,
    ) -> bool {
        let allowed_idle_bytes =
            maximum_total_retained_bytes.saturating_sub(incoming_context_bytes);
        self.evict_to_fit_budget(allowed_idle_bytes)
    }

    /// Inserts a newly finished session according to slot-0 protection and LRU
    /// secondary placement, respecting `max_total_bytes` when provided.
    pub fn retain(&mut self, session: RetainedLiveTurnSession, max_total_bytes: Option<u64>) {
        let slot_zero_tokens = self
            .slot_zero
            .as_ref()
            .map(|existing| existing.committed_token_ids.len());
        let placement = decide_retained_slot_placement(
            self.capacity,
            slot_zero_tokens,
            session.committed_token_ids.len(),
        );
        match placement {
            RetainedSlotPlacement::SecondaryPreservingSlotZero => {
                self.push_secondary_lru(session);
            }
            RetainedSlotPlacement::SlotZero => {
                if let Some(previous_slot_zero) = self.slot_zero.replace(session)
                    && self.capacity >= 2
                {
                    self.push_secondary_lru(previous_slot_zero);
                }
            }
        }
        if let Some(budget_bytes) = max_total_bytes {
            let _ = self.evict_to_fit_budget(budget_bytes);
        }
    }

    /// Finds and adopts the deepest compatible retained session across all
    /// pooled slots without disturbing non-matching protected slots.
    ///
    /// When `capacity == 1`, an unmatched request drops the solo slot just like
    /// the original single-slot behavior. When `capacity >= 2`, unmatched short
    /// side requests leave protected slot 0 untouched in memory so the long
    /// conversation keeps its live `astro_decoder_state_cache` across helper calls.
    pub fn adopt_best_matching<F>(
        &mut self,
        prompt_token_ids: &[u32],
        block_causal_inputs: &[AstroSsdPromptCacheBlockCausalInput],
        block_token_count: usize,
        disk_restored_token_count: usize,
        mut is_complete_parent_durable: F,
    ) -> Result<AdoptedPooledTurnSession, (WorkerInMemoryPrefixAdoptionOutcome, bool)>
    where
        F: FnMut(&RetainedLiveTurnSession, usize) -> bool,
    {
        if self.is_empty() {
            return Err((WorkerInMemoryPrefixAdoptionOutcome::NoRetainedState, false));
        }

        let mut best_match: Option<(Option<usize>, LiveTurnCheckpointKind, usize, usize)> = None;
        let mut saw_shorter_than_disk = false;

        let candidate_sessions = self
            .slot_zero
            .as_ref()
            .map(|session| (None, session))
            .into_iter()
            .chain(
                self.secondary_slots
                    .iter()
                    .enumerate()
                    .map(|(secondary_index, session)| (Some(secondary_index), session)),
            );

        for (slot_location, candidate_session) in candidate_sessions {
            match evaluate_session_candidate(
                candidate_session,
                prompt_token_ids,
                block_causal_inputs,
                block_token_count,
                disk_restored_token_count,
                &mut is_complete_parent_durable,
            ) {
                Ok((kind, checkpoint_index, adopted_tokens)) => {
                    let is_better = best_match
                        .as_ref()
                        .is_none_or(|(_, _, _, best_tokens)| adopted_tokens > *best_tokens);
                    if is_better {
                        best_match = Some((slot_location, kind, checkpoint_index, adopted_tokens));
                    }
                }
                Err(WorkerInMemoryPrefixAdoptionOutcome::RetainedStateShorter) => {
                    saw_shorter_than_disk = true;
                }
                Err(_) => {}
            }
        }

        if let Some((slot_location, checkpoint_kind, checkpoint_index, adopted_tokens)) = best_match
        {
            let (session, was_slot_zero) = match slot_location {
                None => (
                    self.slot_zero
                        .take()
                        .expect("matched slot 0 must still be present"),
                    true,
                ),
                Some(secondary_index) => (self.secondary_slots.remove(secondary_index), false),
            };
            return Ok(AdoptedPooledTurnSession {
                session,
                checkpoint_kind,
                checkpoint_index,
                adopted_tokens,
                was_slot_zero,
            });
        }

        let outcome = if saw_shorter_than_disk {
            WorkerInMemoryPrefixAdoptionOutcome::RetainedStateShorter
        } else {
            WorkerInMemoryPrefixAdoptionOutcome::ChainMismatch
        };
        // In solo 1-slot mode, drop the unadoptable session immediately to free
        // buffers before prompt prefill. In multi-slot mode (`capacity >= 2`),
        // leave slot 0 intact so short helper/title calls never evict a pinned
        // long conversation!
        let dropped_unmatched = if self.capacity <= 1 {
            self.clear()
        } else {
            false
        };
        Err((outcome, dropped_unmatched))
    }

    fn push_secondary_lru(&mut self, session: RetainedLiveTurnSession) {
        let max_secondary = self.capacity.saturating_sub(1);
        if max_secondary == 0 {
            return;
        }
        while self.secondary_slots.len() >= max_secondary {
            self.secondary_slots.remove(0);
        }
        self.secondary_slots.push(session);
    }
}

fn evaluate_session_candidate<F>(
    retained_session: &RetainedLiveTurnSession,
    prompt_token_ids: &[u32],
    block_causal_inputs: &[AstroSsdPromptCacheBlockCausalInput],
    block_token_count: usize,
    disk_restored_token_count: usize,
    is_complete_parent_durable: &mut F,
) -> Result<(LiveTurnCheckpointKind, usize, usize), WorkerInMemoryPrefixAdoptionOutcome>
where
    F: FnMut(&RetainedLiveTurnSession, usize) -> bool,
{
    let Some((checkpoint_kind, checkpoint_index)) = retained_session.select_best_checkpoint(
        prompt_token_ids,
        block_causal_inputs,
        block_token_count,
    ) else {
        return Err(WorkerInMemoryPrefixAdoptionOutcome::ChainMismatch);
    };
    let adopted_tokens = retained_session.checkpoints[checkpoint_index].1.token_count;
    if disk_restored_token_count > adopted_tokens {
        return Err(WorkerInMemoryPrefixAdoptionOutcome::RetainedStateShorter);
    }
    let complete_blocks = adopted_tokens.checked_div(block_token_count).unwrap_or(0);
    if !is_complete_parent_durable(retained_session, complete_blocks) {
        return Err(WorkerInMemoryPrefixAdoptionOutcome::ChainMismatch);
    }
    Ok((checkpoint_kind, checkpoint_index, adopted_tokens))
}
