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
                let child_tok = inputs.candidate_ids[(slot + 1) * inputs.candidate_count + child_c];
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
        let actual = select_host_best_first_tree(predecessor, successor, inputs, options, noise);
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
    let oob_tree = select_host_linear_chain(&predecessor, &successor, &oob_inputs, &options, None);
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
            for bypass_slot0_selector in [false, true] {
                let options = DraftTreeOptions {
                    children_per_node,
                    sampling_temperature: 1.0,
                    post_edge_logit_softcap,
                    bypass_slot0_selector,
                    ..DraftTreeOptions::dense_branching_tree_with_budget(7)
                };
                assert_matches_best_first(&predecessor, &successor, &inputs, &lattice, &options);
            }
        }
    }
    for bypass_slot0_selector in [false, true] {
        let linear_softcapped = DraftTreeOptions {
            sampling_temperature: 1.0,
            post_edge_logit_softcap: Some(30.0),
            bypass_slot0_selector,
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
