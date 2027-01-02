//! Host-side linear-chain and lazy best-first DFlash2 candidate selector.
//!
//! Scoring `K = 16` candidates against each expanded parent takes ~15–25 µs on
//! the host CPU using host-resident Q8 codebooks (`HostQ8Codebook`), eliminating
//! both the GPU `K x K` bilinear lattice kernel launch and ~135 MiB of wired
//! MLX GPU active memory for the two 248K codebooks on both linear chains and
//! compact branching trees (`node_budget <= 7`, issue #3778).

#[cfg(feature = "direct-mlx")]
use mlx_bridge::{MlxArray, MlxDtype};
#[cfg(feature = "direct-mlx")]
use runtime_integration::{MlxRuntime, MlxRuntimeError};

#[cfg(feature = "direct-mlx")]
use super::draft_lattice::SlotCandidates;
use super::draft_tree::{
    DraftTree, DraftTreeOptions, FrontierNode, KeyedNoise, apply_optional_softcap, best_candidates,
    best_frontier_index,
};
#[cfg(feature = "direct-mlx")]
use super::drafter_weights::CandidateSelectorWeights;
use super::selector_codebook::HostQ8Codebook;

#[cfg(feature = "direct-mlx")]
struct HostSelectorReadback<'weights> {
    predecessor: &'weights HostQ8Codebook,
    successor: &'weights HostQ8Codebook,
    depth: usize,
    candidate_count: usize,
    rank: usize,
    candidate_ids: Vec<u32>,
    unary_scores: Vec<f32>,
    projected: Vec<f32>,
}

#[cfg(feature = "direct-mlx")]
impl HostSelectorReadback<'_> {
    fn as_inputs(&self, anchor_token_id: u32, anchor_position: u64) -> HostLinearChainInputs<'_> {
        HostLinearChainInputs {
            depth: self.depth,
            candidate_count: self.candidate_count,
            rank: self.rank,
            candidate_ids: &self.candidate_ids,
            unary_scores: &self.unary_scores,
            projected: &self.projected,
            anchor_token_id,
            anchor_position,
        }
    }
}

#[cfg(feature = "direct-mlx")]
fn read_host_selector_inputs<'weights>(
    runtime: &MlxRuntime,
    weights: &'weights CandidateSelectorWeights,
    proposal_hidden_rows: &MlxArray,
    candidates: SlotCandidates,
    operation: &'static str,
) -> Result<HostSelectorReadback<'weights>, MlxRuntimeError> {
    let (Some(predecessor), Some(successor)) = (
        weights.predecessor_codebook.as_host_q8(),
        weights.successor_codebook.as_host_q8(),
    ) else {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation,
            description: "candidate selector codebooks are not host-resident Q8".to_owned(),
        });
    };
    let slot_count = candidates.token_ids.shape()[0];
    let candidate_count = candidates.token_ids.shape()[1];
    let projected = weights
        .hidden_projection
        .forward(runtime, proposal_hidden_rows)?;
    let rank = projected.shape()[2];
    let projected_2d = runtime.reshape(&projected, &[slot_count, rank])?;
    let projected_f32 = runtime.astype(&projected_2d, MlxDtype::Float32)?;
    runtime.evaluate_arrays(&[&candidates.token_ids, &candidates.logits, &projected_f32])?;

    Ok(HostSelectorReadback {
        predecessor,
        successor,
        depth: slot_count as usize,
        candidate_count: candidate_count as usize,
        rank: rank as usize,
        candidate_ids: candidates.token_ids.to_vec_u32()?,
        unary_scores: candidates.logits.to_vec_f32()?,
        projected: projected_f32.to_vec_f32()?,
    })
}

/// Evaluates `candidates` and the small `[slots, rank]` selector projection on
/// the GPU in one sync, then runs host-side linear-chain (`children == 1`) or
/// lazy best-first (`children > 1`) selection using `weights`' host-resident Q8
/// codebooks.
#[cfg(feature = "direct-mlx")]
#[allow(clippy::too_many_arguments)]
pub fn select_host_best_first_tree_from_candidates(
    runtime: &MlxRuntime,
    weights: &CandidateSelectorWeights,
    proposal_hidden_rows: &MlxArray,
    candidates: SlotCandidates,
    anchor_token_id: u32,
    anchor_position: u64,
    options: &DraftTreeOptions,
    keyed_noise: Option<&dyn KeyedNoise>,
) -> Result<DraftTree, MlxRuntimeError> {
    let readback = read_host_selector_inputs(
        runtime,
        weights,
        proposal_hidden_rows,
        candidates,
        "host best-first candidate selection",
    )?;
    let inputs = readback.as_inputs(anchor_token_id, anchor_position);
    Ok(select_host_best_first_tree(
        readback.predecessor,
        readback.successor,
        &inputs,
        options,
        keyed_noise,
    ))
}

/// Evaluates `candidates` and the small `[slots, rank]` selector projection on
/// the GPU in one sync, then selects the linear causal chain on the host using
/// `weights`' host-resident Q8 codebooks.
#[cfg(feature = "direct-mlx")]
#[allow(clippy::too_many_arguments)]
pub fn select_host_linear_chain_from_candidates(
    runtime: &MlxRuntime,
    weights: &CandidateSelectorWeights,
    proposal_hidden_rows: &MlxArray,
    candidates: SlotCandidates,
    anchor_token_id: u32,
    anchor_position: u64,
    options: &DraftTreeOptions,
    keyed_noise: Option<&dyn KeyedNoise>,
) -> Result<DraftTree, MlxRuntimeError> {
    select_host_best_first_tree_from_candidates(
        runtime,
        weights,
        proposal_hidden_rows,
        candidates,
        anchor_token_id,
        anchor_position,
        options,
        keyed_noise,
    )
}

/// Selects one linear Semi-AR block of `candidates` using host-resident Q8
/// codebooks, returning `(token_ids, step_probabilities)` where each step
/// probability is the **noise-free** `softmax(capped / temperature)[chosen]`
/// (matching `semiar_walk.metal`'s calibrated landing probability), while
/// candidate selection itself still applies `keyed_noise` when sampling.
#[cfg(feature = "direct-mlx")]
#[allow(clippy::too_many_arguments)]
pub fn select_host_semi_ar_block_from_candidates(
    runtime: &MlxRuntime,
    weights: &CandidateSelectorWeights,
    proposal_hidden_rows: &MlxArray,
    candidates: SlotCandidates,
    initial_predecessor_token_id: u32,
    first_slot_position: u64,
    options: &DraftTreeOptions,
    bypass_first_slot_selector: bool,
    keyed_noise: Option<&dyn KeyedNoise>,
) -> Result<(Vec<u32>, Vec<f32>), MlxRuntimeError> {
    let readback = read_host_selector_inputs(
        runtime,
        weights,
        proposal_hidden_rows,
        candidates,
        "host Semi-AR block selection",
    )?;
    let inputs = readback.as_inputs(
        initial_predecessor_token_id,
        first_slot_position.saturating_sub(1),
    );
    Ok(select_host_semi_ar_block(
        readback.predecessor,
        readback.successor,
        &inputs,
        options,
        bypass_first_slot_selector,
        keyed_noise,
    ))
}

/// Pure host-side Semi-AR block selection returning `(token_ids, step_probs)`
/// with noise-free conditional probabilities for accurate reach gating (`tau = 0.5`).
#[must_use]
pub fn select_host_semi_ar_block(
    predecessor: &HostQ8Codebook,
    successor: &HostQ8Codebook,
    inputs: &HostLinearChainInputs<'_>,
    options: &DraftTreeOptions,
    bypass_first_slot_selector: bool,
    keyed_noise: Option<&dyn KeyedNoise>,
) -> (Vec<u32>, Vec<f32>) {
    let steps = inputs.depth;
    let mut token_ids = Vec::with_capacity(steps);
    let mut step_probabilities = Vec::with_capacity(steps);
    if steps == 0 || inputs.candidate_count == 0 {
        return (token_ids, step_probabilities);
    }
    let temperature = match keyed_noise {
        Some(_) => options.sampling_temperature.max(1e-6),
        None => 1.0,
    };
    let mut weighted_parent = vec![0.0_f32; inputs.rank];
    let mut clean_scaled = Vec::with_capacity(inputs.candidate_count);
    let mut parent_token_id = inputs.anchor_token_id;

    for depth in 0..steps {
        let bypass = depth == 0 && bypass_first_slot_selector;
        if !bypass {
            let projected_row = &inputs.projected[depth * inputs.rank..(depth + 1) * inputs.rank];
            predecessor.fill_weighted_row(parent_token_id, projected_row, &mut weighted_parent);
        }
        let row_start = depth * inputs.candidate_count;
        let (best_index, clean_max) = collect_slot_scores(
            successor,
            &weighted_parent,
            inputs,
            depth,
            options,
            bypass,
            keyed_noise,
            temperature,
            false,
            &mut clean_scaled,
        );
        let exp_sum: f64 = clean_scaled
            .iter()
            .map(|&clean| (clean - clean_max).exp())
            .sum();
        let own_prob = ((clean_scaled[best_index] - clean_max).exp() / exp_sum.max(1e-30))
            .clamp(0.0, 1.0) as f32;
        let chosen_token_id = inputs.candidate_ids[row_start + best_index];
        token_ids.push(chosen_token_id);
        step_probabilities.push(own_prob);
        parent_token_id = chosen_token_id;
    }
    (token_ids, step_probabilities)
}

/// Host-resident tensors read back from the GPU for one linear-chain round.
pub struct HostLinearChainInputs<'inputs> {
    pub depth: usize,
    pub candidate_count: usize,
    pub rank: usize,
    pub candidate_ids: &'inputs [u32],
    pub unary_scores: &'inputs [f32],
    pub projected: &'inputs [f32],
    pub anchor_token_id: u32,
    pub anchor_position: u64,
}

/// Pure host-side linear-chain search (`children_per_node = 1`) matching
/// `best_first_draft_tree`'s exact scoring, normalization, and tie-breaking.
#[must_use]
pub fn select_host_linear_chain(
    predecessor: &HostQ8Codebook,
    successor: &HostQ8Codebook,
    inputs: &HostLinearChainInputs<'_>,
    options: &DraftTreeOptions,
    keyed_noise: Option<&dyn KeyedNoise>,
) -> DraftTree {
    let steps = options.node_budget.min(inputs.depth);
    let mut tree = DraftTree {
        token_ids: Vec::with_capacity(steps),
        parent_indices: Vec::with_capacity(steps),
        depths: Vec::with_capacity(steps),
        reach_probabilities: Vec::with_capacity(steps),
    };
    if steps == 0 || inputs.candidate_count == 0 {
        return tree;
    }
    let temperature = match keyed_noise {
        Some(_) => options.sampling_temperature.max(1e-6),
        None => 1.0,
    };
    let mut weighted_parent = vec![0.0_f32; inputs.rank];
    let mut slot_scores = Vec::with_capacity(inputs.candidate_count);
    let mut parent_token_id = inputs.anchor_token_id;
    let mut cumulative_log_probability = 0.0_f64;

    for depth in 0..steps {
        let projected_row = &inputs.projected[depth * inputs.rank..(depth + 1) * inputs.rank];
        predecessor.fill_weighted_row(parent_token_id, projected_row, &mut weighted_parent);
        let chosen_index = score_linear_slot(
            successor,
            &weighted_parent,
            inputs,
            depth,
            options,
            keyed_noise,
            temperature,
            &mut slot_scores,
        );
        let row_start = depth * inputs.candidate_count;
        let chosen_token_id = inputs.candidate_ids[row_start + chosen_index];
        cumulative_log_probability += slot_scores[chosen_index];
        tree.token_ids.push(chosen_token_id);
        tree.parent_indices
            .push(if depth == 0 { None } else { Some(depth - 1) });
        tree.depths.push(depth);
        tree.reach_probabilities
            .push(cumulative_log_probability.exp().clamp(0.0, 1.0) as f32);
        parent_token_id = chosen_token_id;
    }
    tree
}

#[allow(clippy::too_many_arguments)]
fn collect_slot_scores(
    successor: &HostQ8Codebook,
    weighted_parent: &[f32],
    inputs: &HostLinearChainInputs<'_>,
    depth: usize,
    options: &DraftTreeOptions,
    bypass_selector: bool,
    keyed_noise: Option<&dyn KeyedNoise>,
    temperature: f64,
    store_noisy_scaled: bool,
    out_scores: &mut Vec<f64>,
) -> (usize, f64) {
    out_scores.clear();
    let row_start = depth * inputs.candidate_count;
    let candidate_position = inputs.anchor_position + 1 + depth as u64;
    let mut stored_max = f64::NEG_INFINITY;
    let mut best_pick_score = f64::NEG_INFINITY;
    let mut best_index = 0usize;
    for candidate_index in 0..inputs.candidate_count {
        let token_id = inputs.candidate_ids[row_start + candidate_index];
        let unary = f64::from(inputs.unary_scores[row_start + candidate_index]);
        let edge = if bypass_selector {
            0.0
        } else {
            f64::from(successor.dot_weighted_row(token_id, weighted_parent))
        };
        let combined = unary + options.edge_weight * edge;
        let capped = apply_optional_softcap(combined, options.post_edge_logit_softcap);
        let clean = capped / temperature;
        let noisy = match keyed_noise {
            Some(noise) => clean + options.noise_weight * noise.draw(candidate_position, token_id),
            None => clean,
        };
        let (stored, pick) = if store_noisy_scaled {
            let scaled = noisy / options.score_temperature;
            (scaled, scaled)
        } else {
            (clean, noisy)
        };
        stored_max = stored_max.max(stored);
        if pick > best_pick_score {
            best_pick_score = pick;
            best_index = candidate_index;
        }
        out_scores.push(stored);
    }
    (best_index, stored_max)
}

#[allow(clippy::too_many_arguments)]
fn score_linear_slot(
    successor: &HostQ8Codebook,
    weighted_parent: &[f32],
    inputs: &HostLinearChainInputs<'_>,
    depth: usize,
    options: &DraftTreeOptions,
    keyed_noise: Option<&dyn KeyedNoise>,
    temperature: f64,
    slot_scores: &mut Vec<f64>,
) -> usize {
    let bypass = depth == 0 && options.bypass_slot0_selector;
    let (best_index, maximum) = collect_slot_scores(
        successor,
        weighted_parent,
        inputs,
        depth,
        options,
        bypass,
        keyed_noise,
        temperature,
        true,
        slot_scores,
    );
    let mut exponential_sum = 0.0_f64;
    for score in slot_scores.iter_mut() {
        *score -= maximum;
        exponential_sum += score.exp();
    }
    let normalizer = exponential_sum.ln();
    for score in slot_scores.iter_mut() {
        *score -= normalizer;
    }
    best_index
}

/// Pure host-side lazy best-first tree search matching `best_first_draft_tree`
/// bit-for-bit for any `children_per_node` (`1..=16`) while evaluating edge
/// products only for the `<= node_budget` parents actually expanded (#3778).
#[must_use]
pub fn select_host_best_first_tree(
    predecessor: &HostQ8Codebook,
    successor: &HostQ8Codebook,
    inputs: &HostLinearChainInputs<'_>,
    options: &DraftTreeOptions,
    keyed_noise: Option<&dyn KeyedNoise>,
) -> DraftTree {
    if options.is_linear_chain() {
        return select_host_linear_chain(predecessor, successor, inputs, options, keyed_noise);
    }
    let mut tree = DraftTree::default();
    if options.node_budget == 0 || inputs.depth == 0 || inputs.candidate_count == 0 {
        return tree;
    }
    let temperature = match keyed_noise {
        Some(_) => options.sampling_temperature.max(1e-6),
        None => 1.0,
    };
    let mut weighted_parent = vec![0.0_f32; inputs.rank];
    let mut slot_scores = Vec::with_capacity(inputs.candidate_count);
    let mut frontier: Vec<FrontierNode> = Vec::with_capacity(options.node_budget * 4);
    let mut expand = |point: (Option<usize>, u32, usize, f64), frontier: &mut Vec<FrontierNode>| {
        expand_host_frontier(
            predecessor,
            successor,
            inputs,
            options,
            keyed_noise,
            temperature,
            point,
            &mut weighted_parent,
            &mut slot_scores,
            frontier,
        );
    };
    expand((None, inputs.anchor_token_id, 0, 0.0), &mut frontier);
    while !frontier.is_empty() && tree.token_ids.len() < options.node_budget {
        let chosen = frontier.swap_remove(best_frontier_index(&frontier));
        let chosen_index = tree.push_frontier_node(chosen);
        if chosen.depth + 1 < inputs.depth && tree.token_ids.len() < options.node_budget {
            expand(
                (
                    Some(chosen_index),
                    chosen.token_id,
                    chosen.depth + 1,
                    chosen.path_score,
                ),
                &mut frontier,
            );
        }
    }
    tree
}

#[allow(clippy::too_many_arguments)]
fn expand_host_frontier(
    predecessor: &HostQ8Codebook,
    successor: &HostQ8Codebook,
    inputs: &HostLinearChainInputs<'_>,
    options: &DraftTreeOptions,
    keyed_noise: Option<&dyn KeyedNoise>,
    temperature: f64,
    (parent_index, parent_token_id, depth, parent_path_score): (Option<usize>, u32, usize, f64),
    weighted_parent: &mut [f32],
    slot_scores: &mut Vec<f64>,
    frontier: &mut Vec<FrontierNode>,
) {
    let projected_row = &inputs.projected[depth * inputs.rank..(depth + 1) * inputs.rank];
    predecessor.fill_weighted_row(parent_token_id, projected_row, weighted_parent);
    let _ = score_linear_slot(
        successor,
        weighted_parent,
        inputs,
        depth,
        options,
        keyed_noise,
        temperature,
        slot_scores,
    );
    let row_start = depth * inputs.candidate_count;
    for candidate_index in best_candidates(slot_scores, options.children_per_node) {
        frontier.push(FrontierNode {
            path_score: parent_path_score + slot_scores[candidate_index],
            parent_index,
            candidate_index,
            token_id: inputs.candidate_ids[row_start + candidate_index],
            depth,
        });
    }
}

#[cfg(test)]
#[path = "host_linear_chain_selector_tests.rs"]
mod tests;
