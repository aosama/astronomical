//! Route-demand recording into the phase-split evidence streams.
//!
//! All three production record paths — the routed dispatch in a family's forward (Qwen's `forward.rs`),
//! the read-through residency path, and the deferred routes of seated
//! complete layers — funnel through this single dispatch, so the phase field
//! alone decides which stream receives a sighting. No call site needs to
//! know the split exists.

use super::AstroExpertCache;
use super::demand_phase::ExpertDemandPhase;
use engine_core::expert_paging::ExpertSlotPage;

impl<Page: ExpertSlotPage> AstroExpertCache<Page> {
    /// Records one forward's routed selection into the current phase's
    /// stream.
    ///
    /// Prefill evidence carries the chunk weight (the final-chunk token
    /// density boost); decode evidence always records at plain weight so
    /// lifetime counts stay comparable across tokens, requests, and the
    /// sessions they persist into.
    pub fn record_expert_demand(
        &mut self,
        layer_index: usize,
        expert_capacity: usize,
        selected_expert_ids: &[usize],
    ) {
        self.record_expert_demand_at_prefill_weight(
            layer_index,
            expert_capacity,
            selected_expert_ids,
            self.demand_assignment_weight,
        );
    }

    /// This request's prompt demand and the lifetime reply demand, each per
    /// layer per expert, as they stand now: what a recorded reply keeps of
    /// where its experts' heat came from.
    #[must_use]
    pub fn demand_counts_snapshot(&self) -> (Vec<Vec<u64>>, Vec<Vec<u64>>) {
        (
            self.prefill_demand_counts_by_layer.clone(),
            self.decode_demand_counts_by_layer.clone(),
        )
    }

    /// The prompt-demand weight a route built now would record under.
    #[must_use]
    pub const fn prefill_demand_assignment_weight(&self) -> u64 {
        self.demand_assignment_weight
    }

    /// [`Self::record_expert_demand`] for a route built earlier, under the
    /// prompt-demand weight in force when it was built.
    ///
    /// A prompt read one layer at a time builds the routes of every span of
    /// a layer before it records them, and only the last span carries the
    /// final-chunk boost; recording all of them at the weight in force
    /// afterwards would boost the whole prompt alike.
    pub fn record_expert_demand_at_prefill_weight(
        &mut self,
        layer_index: usize,
        expert_capacity: usize,
        selected_expert_ids: &[usize],
        prefill_demand_assignment_weight: u64,
    ) {
        match self.demand_phase {
            ExpertDemandPhase::Prefill => record_selection_into_layer(
                &mut self.prefill_demand_counts_by_layer,
                layer_index,
                expert_capacity,
                selected_expert_ids,
                prefill_demand_assignment_weight,
            ),
            ExpertDemandPhase::Decode => record_selection_into_layer(
                &mut self.decode_demand_counts_by_layer,
                layer_index,
                expert_capacity,
                selected_expert_ids,
                1,
            ),
        }
    }
}

/// Pure: adds one weighted sighting of every selected expert into its
/// layer's counter vector, sizing the vector to the layer's expert capacity
/// on first contact. A phase weight of zero floors at one so a configured
/// zero can never silently discard real routing evidence.
fn record_selection_into_layer(
    demand_counts_by_layer: &mut [Vec<u64>],
    layer_index: usize,
    expert_capacity: usize,
    selected_expert_ids: &[usize],
    assignment_weight: u64,
) {
    let Some(layer_demand_counts) = demand_counts_by_layer.get_mut(layer_index) else {
        return;
    };
    if layer_demand_counts.len() < expert_capacity {
        layer_demand_counts.resize(expert_capacity, 0);
    }
    let effective_assignment_weight = assignment_weight.max(1);
    for expert_id in selected_expert_ids {
        if let Some(demand_count) = layer_demand_counts.get_mut(*expert_id) {
            *demand_count = demand_count.saturating_add(effective_assignment_weight);
        }
    }
}
