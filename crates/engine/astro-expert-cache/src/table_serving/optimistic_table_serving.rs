//! Optimistic reply-token serving history and speculative way selection.

use std::cell::Cell;

/// A way to serve a reply token in one evaluation that can turn out wrong,
/// in which case the token is served again the exact way.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpeculativeWay {
    /// Each partly held layer looks its route up in its table inside the
    /// graph, reading missing experts into the table. Wrong only when a
    /// lookup refuses.
    InGraphLookups,
    /// Every routed expert is assumed held. Wrong whenever one was not.
    Optimistic,
}

/// What recent reply tokens say about serving the next one optimistically.
#[derive(Debug, Default)]
pub struct OptimisticServingHistory {
    /// Whether the token before this one was served without reading any
    /// expert from storage. It starts false: the first token of a model has
    /// no token before it to vouch for the `astro_expert_cache`.
    previous_token_was_served_from_memory: Cell<bool>,
    /// Reply tokens served optimistically since the model loaded, and how
    /// many of them had to be run again.
    optimistic_token_count: Cell<u64>,
    rerun_token_count: Cell<u64>,
}

impl OptimisticServingHistory {
    #[must_use]
    pub fn previous_token_was_served_from_memory(&self) -> bool {
        self.previous_token_was_served_from_memory.get()
    }

    pub fn set_previous_token_was_served_from_memory(&self, served_from_memory: bool) {
        self.previous_token_was_served_from_memory
            .set(served_from_memory);
    }

    pub fn record_optimistic_token(&self) -> u64 {
        let updated_count = self.optimistic_token_count.get().saturating_add(1);
        self.optimistic_token_count.set(updated_count);
        updated_count
    }

    pub fn record_rerun_token(&self) -> u64 {
        let updated_count = self.rerun_token_count.get().saturating_add(1);
        self.rerun_token_count.set(updated_count);
        updated_count
    }

    #[must_use]
    pub fn optimistic_token_count(&self) -> u64 {
        self.optimistic_token_count.get()
    }

    #[must_use]
    pub fn rerun_token_count(&self) -> u64 {
        self.rerun_token_count.get()
    }
}
