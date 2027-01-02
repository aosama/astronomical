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
    let (Some(predecessor), Some(successor)) = (
        weights.predecessor_codebook.as_host_q8(),
        weights.successor_codebook.as_host_q8(),
    ) else {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "host best-first candidate selection",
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

    let candidate_ids = candidates.token_ids.to_vec_u32()?;
    let unary_scores = candidates.logits.to_vec_f32()?;
    let projected_values = projected_f32.to_vec_f32()?;
    Ok(select_host_best_first_tree(
        predecessor,
        successor,
        &HostLinearChainInputs {
            depth: slot_count as usize,
            candidate_count: candidate_count as usize,
            rank: rank as usize,
            candidate_ids: &candidate_ids,
            unary_scores: &unary_scores,
            projected: &projected_values,
            anchor_token_id,
            anchor_position,
        },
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
    slot_scores.clear();
    let row_start = depth * inputs.candidate_count;
    let candidate_position = inputs.anchor_position + 1 + depth as u64;
    let mut maximum = f64::NEG_INFINITY;
    let mut best_index = 0usize;
    for candidate_index in 0..inputs.candidate_count {
        let token_id = inputs.candidate_ids[row_start + candidate_index];
        let unary = f64::from(inputs.unary_scores[row_start + candidate_index]);
        let edge = f64::from(successor.dot_weighted_row(token_id, weighted_parent));
        let combined = unary + options.edge_weight * edge;
        let capped = apply_optional_softcap(combined, options.post_edge_logit_softcap);
        let mut score = capped / temperature;
        if let Some(noise) = keyed_noise {
            score += options.noise_weight * noise.draw(candidate_position, token_id);
        }
        let scaled = score / options.score_temperature;
        if scaled > maximum {
            maximum = scaled;
            best_index = candidate_index;
        }
        slot_scores.push(scaled);
    }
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
mod tests {
    use super::{HostLinearChainInputs, select_host_best_first_tree, select_host_linear_chain};
    use crate::speculative_decoding::dflash_drafter::draft_tree::{
        DraftLattice, DraftTreeOptions, KeyedNoise, best_first_draft_tree,
    };
    use crate::speculative_decoding::dflash_drafter::selector_codebook::HostQ8Codebook;

    struct FixedNoise;
    impl KeyedNoise for FixedNoise {
        fn draw(&self, absolute_position: u64, token_id: u32) -> f64 {
            let mixed = absolute_position.wrapping_mul(31) ^ u64::from(token_id).wrapping_mul(17);
            ((mixed % 100) as f64) * 0.01 - 0.5
        }
    }

    fn synthetic_codebook(vocabulary_size: usize, rank: usize, seed: u32) -> HostQ8Codebook {
        let words_per_row = rank / 4;
        let groups_per_row = rank / 64;
        let mut packed_words = Vec::with_capacity(vocabulary_size * words_per_row);
        let mut scales = Vec::with_capacity(vocabulary_size * groups_per_row);
        let mut biases = Vec::with_capacity(vocabulary_size * groups_per_row);
        for row in 0..vocabulary_size {
            for w in 0..words_per_row {
                let b0 = ((row * 7 + w * 13 + seed as usize) & 0xFF) as u32;
                let b1 = ((row * 11 + w * 5 + seed as usize) & 0xFF) as u32;
                let b2 = ((row * 3 + w * 19 + seed as usize) & 0xFF) as u32;
                let b3 = ((row * 17 + w * 23 + seed as usize) & 0xFF) as u32;
                packed_words.push(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
            for g in 0..groups_per_row {
                scales.push(0.01 * (1.0 + ((row + g) % 5) as f32));
                biases.push(-0.5 + 0.1 * ((row + g) % 4) as f32);
            }
        }
        HostQ8Codebook::from_parts(packed_words, scales, biases, vocabulary_size, rank)
            .expect("valid synthetic codebook")
    }

    fn reference_lattice_from_codebooks(
        predecessor: &HostQ8Codebook,
        successor: &HostQ8Codebook,
        inputs: &HostLinearChainInputs<'_>,
    ) -> DraftLattice {
        let mut weighted_parent = vec![0.0_f32; inputs.rank];
        predecessor.fill_weighted_row(
            inputs.anchor_token_id,
            &inputs.projected[0..inputs.rank],
            &mut weighted_parent,
        );
        let anchor_edge_scores: Vec<f32> = (0..inputs.candidate_count)
            .map(|c| successor.dot_weighted_row(inputs.candidate_ids[c], &weighted_parent))
            .collect();
        let mut edge_scores =
            vec![0.0_f32; (inputs.depth - 1) * inputs.candidate_count * inputs.candidate_count];
        for slot in 0..(inputs.depth - 1) {
            for parent_c in 0..inputs.candidate_count {
                let parent_tok = inputs.candidate_ids[slot * inputs.candidate_count + parent_c];
                predecessor.fill_weighted_row(
                    parent_tok,
                    &inputs.projected[(slot + 1) * inputs.rank..(slot + 2) * inputs.rank],
                    &mut weighted_parent,
                );
                for child_c in 0..inputs.candidate_count {
                    let child_tok =
                        inputs.candidate_ids[(slot + 1) * inputs.candidate_count + child_c];
                    edge_scores[slot * inputs.candidate_count * inputs.candidate_count
                        + parent_c * inputs.candidate_count
                        + child_c] = successor.dot_weighted_row(child_tok, &weighted_parent);
                }
            }
        }
        DraftLattice {
            depth: inputs.depth,
            candidate_count: inputs.candidate_count,
            candidate_ids: inputs.candidate_ids.to_vec(),
            unary_scores: inputs.unary_scores.to_vec(),
            anchor_edge_scores,
            edge_scores,
        }
    }

    fn assert_matches_best_first(
        predecessor: &HostQ8Codebook,
        successor: &HostQ8Codebook,
        inputs: &HostLinearChainInputs<'_>,
        lattice: &DraftLattice,
        options: &DraftTreeOptions,
    ) {
        for noise in [None, Some(&FixedNoise as &dyn KeyedNoise)] {
            let expected = best_first_draft_tree(lattice, inputs.anchor_position, options, noise);
            let actual =
                select_host_best_first_tree(predecessor, successor, inputs, options, noise);
            assert_eq!(actual.token_ids, expected.token_ids);
            assert_eq!(actual.parent_indices, expected.parent_indices);
            assert_eq!(actual.depths, expected.depths);
            for (lhs, rhs) in actual
                .reach_probabilities
                .iter()
                .zip(expected.reach_probabilities.iter())
            {
                assert!((lhs - rhs).abs() < 1e-6, "reach mismatch: {lhs} vs {rhs}");
            }
        }
    }

    #[test]
    fn should_match_best_first_draft_tree_on_linear_chains_with_and_without_noise() {
        let (vocab, rank, depth, k) = (32, 64, 4, 4);
        let predecessor = synthetic_codebook(vocab, rank, 3);
        let successor = synthetic_codebook(vocab, rank, 19);
        let candidate_ids: Vec<u32> = (0..(depth * k))
            .map(|index| ((index * 5 + 1) % vocab) as u32)
            .collect();
        let unary_scores: Vec<f32> = (0..(depth * k))
            .map(|index| 2.0 - 0.15 * (index % k) as f32)
            .collect();
        let projected: Vec<f32> = (0..(depth * rank))
            .map(|index| 0.05 * ((index % 7) as f32 - 3.0))
            .collect();
        let inputs = HostLinearChainInputs {
            depth,
            candidate_count: k,
            rank,
            candidate_ids: &candidate_ids,
            unary_scores: &unary_scores,
            projected: &projected,
            anchor_token_id: 7,
            anchor_position: 100,
        };
        let lattice = reference_lattice_from_codebooks(&predecessor, &successor, &inputs);
        let options = DraftTreeOptions {
            sampling_temperature: 0.7,
            ..DraftTreeOptions::linear_causal_chain(depth)
        };

        assert_matches_best_first(&predecessor, &successor, &inputs, &lattice, &options);

        // Boundary / negative: zero node budget and out-of-range anchor token.
        let empty = select_host_linear_chain(
            &predecessor,
            &successor,
            &inputs,
            &DraftTreeOptions::linear_causal_chain(0),
            None,
        );
        assert!(empty.token_ids.is_empty());

        let oob_inputs = HostLinearChainInputs {
            anchor_token_id: 99_999,
            ..inputs
        };
        let oob_tree =
            select_host_linear_chain(&predecessor, &successor, &oob_inputs, &options, None);
        assert_eq!(oob_tree.token_ids.len(), depth);
        assert!(HostQ8Codebook::from_parts(vec![], vec![], vec![], 0, 64).is_none());
        assert!(HostQ8Codebook::from_parts(vec![0; 16], vec![1.0], vec![0.0], 1, 60).is_none());
    }

    #[test]
    fn should_match_best_first_draft_tree_on_branching_trees_with_and_without_noise() {
        let (vocab, rank, depth, k) = (32, 64, 7, 6);
        let predecessor = synthetic_codebook(vocab, rank, 11);
        let successor = synthetic_codebook(vocab, rank, 29);
        let candidate_ids: Vec<u32> = (0..(depth * k))
            .map(|index| ((index * 7 + 3) % vocab) as u32)
            .collect();
        let unary_scores: Vec<f32> = (0..(depth * k))
            .map(|index| 1.5 - 0.12 * (index % k) as f32)
            .collect();
        let projected: Vec<f32> = (0..(depth * rank))
            .map(|index| 0.04 * ((index % 9) as f32 - 4.0))
            .collect();
        let inputs = HostLinearChainInputs {
            depth,
            candidate_count: k,
            rank,
            candidate_ids: &candidate_ids,
            unary_scores: &unary_scores,
            projected: &projected,
            anchor_token_id: 5,
            anchor_position: 256,
        };
        let lattice = reference_lattice_from_codebooks(&predecessor, &successor, &inputs);

        for children_per_node in [2_usize, 3_usize, 16_usize] {
            for post_edge_logit_softcap in [None, Some(30.0)] {
                let options = DraftTreeOptions {
                    children_per_node,
                    sampling_temperature: 1.0,
                    post_edge_logit_softcap,
                    ..DraftTreeOptions::dense_branching_tree_with_budget(7)
                };
                assert_matches_best_first(&predecessor, &successor, &inputs, &lattice, &options);
            }
        }
        let linear_softcapped = DraftTreeOptions {
            sampling_temperature: 1.0,
            post_edge_logit_softcap: Some(30.0),
            ..DraftTreeOptions::linear_causal_chain(depth)
        };
        assert_matches_best_first(
            &predecessor,
            &successor,
            &inputs,
            &lattice,
            &linear_softcapped,
        );
    }
}
