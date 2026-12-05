//! Demand-weighted per-layer warm-slot budgets for the `astro_expert_cache`.
//!
//! Sparse MoE layers do not have uniform routing entropy: early and final
//! layers often concentrate traffic into far fewer experts than middle layers.
//! Allocating slots greedily by marginal hit probability maximizes storage
//! bytes avoided per RAM byte spent: adding a slot of size `B_L` with hit
//! probability `p` saves `p * B_L` storage bytes per token for `B_L` RAM
//! bytes, so the marginal storage-bytes-saved per RAM-byte is simply `p`.
//!
//! A uniform Dirichlet prior (`+1` pseudo-count per expert) smoothly shrinks
//! small-sample or empty histories toward uniform slot counts so short prompts
//! never starve a layer.

/// Per-layer inputs for demand-weighted warm slot allocation.
#[derive(Clone, Debug)]
pub(in crate::qwen3_5_text) struct LayerWarmBudgetInput<'demand> {
    pub expert_capacity: usize,
    pub per_expert_payload_bytes: u64,
    pub is_complete_layer: bool,
    pub prefill_demand_counts: &'demand [u64],
    pub decode_demand_counts: &'demand [u64],
}

/// Allocates per-layer warm slot caps within `warm_budget_bytes`.
///
/// Unseated layers receive at least a safe floor (half the uniform slot share,
/// raised to `minimum_slots_per_layer` when affordable), then remaining budget
/// is distributed greedily by descending marginal hit probability. Complete
/// layers receive zero warm slots because they are already fully resident.
pub(in crate::qwen3_5_text) fn allocate_per_layer_warm_slots(
    warm_budget_bytes: u64,
    layers: &[LayerWarmBudgetInput<'_>],
    minimum_slots_per_layer: usize,
) -> Vec<usize> {
    let mut assigned_slots = vec![0_usize; layers.len()];
    let one_slot_across_unseated_bytes = sum_unseated_expert_payload_bytes(layers);
    if warm_budget_bytes == 0 || one_slot_across_unseated_bytes == 0 {
        return assigned_slots;
    }
    let uniform_slots =
        usize::try_from(u128::from(warm_budget_bytes) / u128::from(one_slot_across_unseated_bytes))
            .unwrap_or(usize::MAX);
    if uniform_slots == 0 {
        return assigned_slots;
    }
    let floor_slots = (uniform_slots / 2)
        .max(minimum_slots_per_layer)
        .min(uniform_slots);
    // Cap per-layer expansion at 4/3 of the uniform share so high-skew 8-bit
    // layers capture their hot set without growing oversized tables whose
    // reallocation copy would spike decode peak memory.
    let ceiling_slots = uniform_slots.saturating_add((uniform_slots / 3).max(1));
    let mut remaining_budget_bytes =
        assign_floor_slots(warm_budget_bytes, layers, floor_slots, &mut assigned_slots);
    let descending_probabilities_by_layer: Vec<Vec<f64>> = layers
        .iter()
        .map(smoothed_descending_hit_probabilities)
        .collect();
    distribute_remaining_budget_greedily(
        &mut remaining_budget_bytes,
        layers,
        &descending_probabilities_by_layer,
        ceiling_slots,
        &mut assigned_slots,
    );
    assigned_slots
}

fn sum_unseated_expert_payload_bytes(layers: &[LayerWarmBudgetInput<'_>]) -> u64 {
    let mut total_bytes = 0_u64;
    for layer in layers {
        if !layer.is_complete_layer && layer.expert_capacity > 0 {
            total_bytes = total_bytes.saturating_add(layer.per_expert_payload_bytes);
        }
    }
    total_bytes
}

fn assign_floor_slots(
    warm_budget_bytes: u64,
    layers: &[LayerWarmBudgetInput<'_>],
    floor_slots: usize,
    assigned_slots: &mut [usize],
) -> u64 {
    let mut remaining_budget_bytes = warm_budget_bytes;
    for (layer_index, layer) in layers.iter().enumerate() {
        if layer.is_complete_layer
            || layer.expert_capacity == 0
            || layer.per_expert_payload_bytes == 0
        {
            continue;
        }
        let max_slots = crate::hot_expert_warm_slot_count(layer.expert_capacity);
        let layer_floor = floor_slots.min(max_slots);
        let floor_bytes = layer
            .per_expert_payload_bytes
            .saturating_mul(u64::try_from(layer_floor).unwrap_or(u64::MAX));
        assigned_slots[layer_index] = layer_floor;
        remaining_budget_bytes = remaining_budget_bytes.saturating_sub(floor_bytes);
    }
    remaining_budget_bytes
}

/// Weight given to lifetime decode demand when both decode and prefill demand
/// exist. Warm tables exist to serve decode; blending normalized distributions
/// prevents a single long prompt (e.g. 5,000 tokens × 10 experts = 50,000
/// assignments) from drowning out decode demand 10:1 and whipsawing per-layer
/// targets into expensive GPU table rebuilds during decode handoff.
const DECODE_DEMAND_BLEND_WEIGHT: f64 = 0.75;
const PREFILL_DEMAND_BLEND_WEIGHT: f64 = 0.25;

fn smoothed_descending_hit_probabilities(layer: &LayerWarmBudgetInput<'_>) -> Vec<f64> {
    if layer.is_complete_layer || layer.expert_capacity == 0 || layer.per_expert_payload_bytes == 0
    {
        return Vec::new();
    }
    let prefill_total =
        sum_bounded_demand_counts(layer.prefill_demand_counts, layer.expert_capacity);
    let decode_total = sum_bounded_demand_counts(layer.decode_demand_counts, layer.expert_capacity);
    let expert_capacity_mass = layer.expert_capacity as f64;
    let prefill_mass = (prefill_total as f64) + expert_capacity_mass;
    let decode_mass = (decode_total as f64) + expert_capacity_mass;
    let mut probabilities = Vec::with_capacity(layer.expert_capacity);
    for expert_id in 0..layer.expert_capacity {
        let prefill_count = layer
            .prefill_demand_counts
            .get(expert_id)
            .copied()
            .unwrap_or(0);
        let decode_count = layer
            .decode_demand_counts
            .get(expert_id)
            .copied()
            .unwrap_or(0);
        let expert_probability = if decode_total == 0 {
            ((prefill_count as f64) + 1.0) / prefill_mass
        } else if prefill_total == 0 {
            ((decode_count as f64) + 1.0) / decode_mass
        } else {
            let decode_probability = ((decode_count as f64) + 1.0) / decode_mass;
            let prefill_probability = ((prefill_count as f64) + 1.0) / prefill_mass;
            DECODE_DEMAND_BLEND_WEIGHT * decode_probability
                + PREFILL_DEMAND_BLEND_WEIGHT * prefill_probability
        };
        probabilities.push(expert_probability);
    }
    probabilities.sort_by(|left, right| right.total_cmp(left));
    probabilities
}

fn sum_bounded_demand_counts(demand_counts: &[u64], expert_capacity: usize) -> u64 {
    let mut total_demand = 0_u64;
    for &expert_demand in demand_counts.iter().take(expert_capacity) {
        total_demand = total_demand.saturating_add(expert_demand);
    }
    total_demand
}

fn distribute_remaining_budget_greedily(
    remaining_budget_bytes: &mut u64,
    layers: &[LayerWarmBudgetInput<'_>],
    descending_probabilities_by_layer: &[Vec<f64>],
    ceiling_slots: usize,
    assigned_slots: &mut [usize],
) {
    while let Some(best_layer_index) = next_best_layer_for_slot(
        *remaining_budget_bytes,
        layers,
        descending_probabilities_by_layer,
        ceiling_slots,
        assigned_slots,
    ) {
        assigned_slots[best_layer_index] += 1;
        *remaining_budget_bytes = remaining_budget_bytes
            .saturating_sub(layers[best_layer_index].per_expert_payload_bytes);
    }
}

fn next_best_layer_for_slot(
    remaining_budget_bytes: u64,
    layers: &[LayerWarmBudgetInput<'_>],
    descending_probabilities_by_layer: &[Vec<f64>],
    ceiling_slots: usize,
    assigned_slots: &[usize],
) -> Option<usize> {
    let mut best_candidate: Option<(usize, f64, usize)> = None;
    for (layer_index, layer) in layers.iter().enumerate() {
        if layer.is_complete_layer
            || layer.per_expert_payload_bytes == 0
            || layer.per_expert_payload_bytes > remaining_budget_bytes
        {
            continue;
        }
        let current_slots = assigned_slots[layer_index];
        let max_slots = crate::hot_expert_warm_slot_count(layer.expert_capacity).min(ceiling_slots);
        if current_slots >= max_slots {
            continue;
        }
        let Some(&marginal_probability) =
            descending_probabilities_by_layer[layer_index].get(current_slots)
        else {
            continue;
        };
        let is_better = match best_candidate {
            None => true,
            Some((_, best_marginal_probability, best_slots)) => {
                marginal_probability > best_marginal_probability
                    || (marginal_probability == best_marginal_probability
                        && current_slots < best_slots)
            }
        };
        if is_better {
            best_candidate = Some((layer_index, marginal_probability, current_slots));
        }
    }
    best_candidate.map(|(layer_index, _, _)| layer_index)
}

#[cfg(test)]
#[path = "per_layer_warm_slot_budget_tests.rs"]
mod tests;
