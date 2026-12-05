//! Per-layer exponentially decayed expert reuse frequency with ghost history.
//!
//! Undecayed `read_count_by_slot` starts every newly seated expert at zero and
//! retains stale counts from earlier prompts forever, causing cold-SSD miss
//! thrashing (78.2 misses/token on the 10 GB Ornith 35B-A3B trace). Replays of
//! that trace showed that exponentially decayed reuse frequency (half-life 48
//! steps, recency tie-break) with ghost history retained across evictions cuts
//! misses from 78.2 to 50.6 per token (-35.3% cold SSD traffic) with ~2.5 KiB
//! of metadata per layer and O(1) lazy decay per access.

use std::cmp::Ordering;

/// Half-life of reuse frequency in per-layer route steps. Chosen from offline
/// replay of the 10 GB 35B-A3B code trace where 32–64 steps sit on the flat
/// optimum for both 1-row and multi-row DFlash2 decode.
const REUSE_HALF_LIFE_STEPS: f32 = 48.0;

/// Per-layer ghost decayed-frequency tracker indexed by expert identifier.
#[derive(Clone, Debug, Default)]
pub(super) struct LayerDecayedFrequency {
    decayed_scores_by_expert: Vec<f32>,
    last_used_step_by_expert: Vec<u64>,
    current_step: u64,
}

impl LayerDecayedFrequency {
    /// Advances this layer's logical step clock by one and records one use for
    /// every expert in `routed_expert_ids`.
    pub(super) fn record_route_step(&mut self, routed_expert_ids: &[usize]) {
        self.current_step = self.current_step.saturating_add(1);
        let step_now = self.current_step;
        for &expert_id in routed_expert_ids {
            self.ensure_capacity(expert_id);
            let decayed_score = self.decayed_score_at(expert_id, step_now);
            self.decayed_scores_by_expert[expert_id] = decayed_score + 1.0;
            self.last_used_step_by_expert[expert_id] = step_now;
        }
    }

    /// Current decayed frequency score of `expert_id`, or `0.0` if never seen.
    #[must_use]
    pub(super) fn current_score(&self, expert_id: usize) -> f32 {
        self.decayed_score_at(expert_id, self.current_step)
    }

    /// Step at which `expert_id` was most recently routed, or `0` if never seen.
    #[must_use]
    pub(super) fn last_used_step(&self, expert_id: usize) -> u64 {
        self.last_used_step_by_expert
            .get(expert_id)
            .copied()
            .unwrap_or(0)
    }

    /// Orders two experts for eviction priority: lower decayed frequency first,
    /// breaking ties by oldest last-use step, then slot index.
    #[must_use]
    pub(super) fn compare_eviction_priority(
        &self,
        left_expert_id: Option<usize>,
        left_slot: usize,
        right_expert_id: Option<usize>,
        right_slot: usize,
    ) -> Ordering {
        let left_score = left_expert_id.map_or(0.0, |expert_id| self.current_score(expert_id));
        let right_score = right_expert_id.map_or(0.0, |expert_id| self.current_score(expert_id));
        let left_last_step = left_expert_id.map_or(0, |expert_id| self.last_used_step(expert_id));
        let right_last_step = right_expert_id.map_or(0, |expert_id| self.last_used_step(expert_id));
        left_score
            .total_cmp(&right_score)
            .then_with(|| left_last_step.cmp(&right_last_step))
            .then_with(|| left_slot.cmp(&right_slot))
    }

    fn decayed_score_at(&self, expert_id: usize, target_step: u64) -> f32 {
        let Some(&stored_score) = self.decayed_scores_by_expert.get(expert_id) else {
            return 0.0;
        };
        if stored_score <= 0.0 {
            return 0.0;
        }
        let last_step = self.last_used_step(expert_id);
        let elapsed_steps = target_step.saturating_sub(last_step);
        if elapsed_steps == 0 {
            return stored_score;
        }
        // Lazy exponential decay: exact match to multiplying all experts by
        // 2^(-1/half_life) on every step without touching untouched entries.
        let decay_factor = (-(elapsed_steps as f32) / REUSE_HALF_LIFE_STEPS).exp2();
        stored_score * decay_factor
    }

    fn ensure_capacity(&mut self, expert_id: usize) {
        let required_len = expert_id.saturating_add(1);
        if self.decayed_scores_by_expert.len() < required_len {
            self.decayed_scores_by_expert.resize(required_len, 0.0);
            self.last_used_step_by_expert.resize(required_len, 0);
        }
    }
}

#[cfg(test)]
#[path = "decayed_frequency_tests.rs"]
mod tests;
