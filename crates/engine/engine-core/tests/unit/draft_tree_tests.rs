use std::collections::HashMap;

use engine_core::speculative_decoding::dflash_drafter::draft_tree::{
    DraftLattice, DraftTree, DraftTreeOptions, KeyedNoise, RenewalRewardCostModel,
    TENSORFOLD_TREE_BLOCK_ROW_COUNT, best_first_draft_tree, served_longest_block_row_count,
    tree_block_row_count,
};
use engine_core::speculative_decoding::dflash_drafter::drafter_configuration::DrafterGeneration;

/// A lattice of `depth` slots with `candidate_count` candidates whose ids are
/// `100 * slot + candidate`, the given logits, and no edge preference.
fn flat_lattice(depth: usize, candidate_count: usize, unary_scores: Vec<f32>) -> DraftLattice {
    let mut candidate_ids = Vec::with_capacity(depth * candidate_count);
    for slot in 0..depth {
        for candidate in 0..candidate_count {
            candidate_ids.push((100 * slot + candidate) as u32);
        }
    }
    DraftLattice::without_edges(depth, candidate_count, candidate_ids, unary_scores)
}

fn options(node_budget: usize, children_per_node: usize) -> DraftTreeOptions {
    DraftTreeOptions {
        node_budget,
        children_per_node,
        ..DraftTreeOptions::default()
    }
}

struct FavouredToken {
    position: u64,
    token_id: u32,
}

impl KeyedNoise for FavouredToken {
    fn draw(&self, absolute_position: u64, token_id: u32) -> f64 {
        if absolute_position == self.position && token_id == self.token_id {
            50.0
        } else {
            0.0
        }
    }
}

#[test]
fn should_size_edgeless_lattices_and_build_best_first_trees_respecting_edges_noise_and_budgets() {
    let three_slots = DraftLattice::without_edges(3, 4, vec![7; 12], vec![0.5; 12]);
    assert_eq!(three_slots.anchor_edge_scores, vec![0.0; 4]);
    assert_eq!(three_slots.edge_scores, vec![0.0; 2 * 4 * 4]);
    assert!(
        DraftLattice::without_edges(0, 4, Vec::new(), Vec::new())
            .edge_scores
            .is_empty()
    );

    let dominant_chain = flat_lattice(3, 3, vec![9.0, 0.0, 0.0, 9.0, 0.0, 0.0, 9.0, 0.0, 0.0]);
    let chain_tree = best_first_draft_tree(&dominant_chain, 10, &options(3, 2), None);
    assert_eq!(chain_tree.token_ids, vec![0, 100, 200]);
    assert_eq!(chain_tree.parent_indices, vec![None, Some(0), Some(1)]);
    assert!(chain_tree.reach_probabilities[0] > 0.9);
    assert!(chain_tree.reach_probabilities[0] >= chain_tree.reach_probabilities[1]);

    let uncertain_first = flat_lattice(2, 2, vec![0.0, 0.0, 20.0, -20.0]);
    let sibling_tree = best_first_draft_tree(&uncertain_first, 0, &options(4, 2), None);
    assert_eq!(&sibling_tree.parent_indices[..2], &[None, None]);
    assert_eq!(&sibling_tree.token_ids[..2], &[0, 1]);

    let mut edge_reordered = flat_lattice(2, 2, vec![5.0, 0.0, 1.0, 0.0]);
    edge_reordered.edge_scores = vec![0.0, 30.0, 0.0, 0.0];
    assert_eq!(
        best_first_draft_tree(&edge_reordered, 0, &options(2, 1), None).token_ids,
        vec![0, 101]
    );

    let single_slot = flat_lattice(1, 3, vec![4.0, 0.0, 0.0]);
    let hit_noise = FavouredToken {
        position: 8,
        token_id: 2,
    };
    let miss_noise = FavouredToken {
        position: 9,
        token_id: 2,
    };
    assert_eq!(
        best_first_draft_tree(&single_slot, 7, &options(1, 1), Some(&hit_noise)).token_ids,
        vec![2]
    );
    assert_eq!(
        best_first_draft_tree(&single_slot, 7, &options(1, 1), Some(&miss_noise)).token_ids,
        vec![0]
    );

    assert_eq!(
        best_first_draft_tree(&uncertain_first, 0, &options(0, 2), None),
        DraftTree::default()
    );
    assert_eq!(
        best_first_draft_tree(&flat_lattice(0, 2, Vec::new()), 0, &options(5, 2), None),
        DraftTree::default()
    );

    let wide_tree = best_first_draft_tree(
        &flat_lattice(4, 16, vec![0.0; 64]),
        0,
        &options(15, 4),
        None,
    );
    assert_eq!(wide_tree.token_ids.len(), 15);
    assert!(wide_tree.depths.iter().all(|&depth| depth < 4));
    let mut child_counts = HashMap::new();
    for (node_index, &parent_opt) in wide_tree.parent_indices.iter().enumerate() {
        *child_counts.entry(parent_opt).or_insert(0_usize) += 1;
        if let Some(parent_index) = parent_opt {
            assert!(parent_index < node_index);
            assert_eq!(
                wide_tree.depths[parent_index] + 1,
                wide_tree.depths[node_index]
            );
        }
    }
    assert!(child_counts.values().all(|&count| count <= 4));
}

#[test]
fn should_compute_block_row_counts_by_generation_and_configure_branching_or_linear_options() {
    for (node_budget, longest_block, expected_rows) in
        [(15, 16, 16), (15, 8, 8), (40, 16, 16), (3, 8, 4), (0, 8, 1)]
    {
        assert_eq!(
            tree_block_row_count(node_budget, longest_block),
            expected_rows
        );
    }
    assert_eq!(
        served_longest_block_row_count(DrafterGeneration::DFlash2, 8),
        TENSORFOLD_TREE_BLOCK_ROW_COUNT
    );
    assert_eq!(
        served_longest_block_row_count(DrafterGeneration::DFlash2, 24),
        24
    );
    assert_eq!(
        served_longest_block_row_count(DrafterGeneration::DFlash, 8),
        8
    );
    assert_eq!(
        served_longest_block_row_count(DrafterGeneration::DFlash, 0),
        0
    );

    let dense = DraftTreeOptions::dense_branching_tree();
    assert_eq!(dense, DraftTreeOptions::default());
    assert!(!dense.is_linear_chain());
    assert_eq!(dense.children_per_node, 16);

    let linear = DraftTreeOptions::linear_causal_chain(7);
    assert!(linear.is_linear_chain());
    assert_eq!((linear.node_budget, linear.children_per_node), (7, 1));
    assert_eq!(
        (
            linear.edge_weight,
            linear.noise_weight,
            linear.score_temperature
        ),
        (1.0, 1.0, 1.0)
    );

    let converted = DraftTreeOptions {
        sampling_temperature: 0.7,
        ..dense
    }
    .as_linear_causal_chain();
    assert!(converted.is_linear_chain());
    assert_eq!(
        (converted.node_budget, converted.sampling_temperature),
        (15, 0.7)
    );
    assert!(DraftTreeOptions::linear_causal_chain(0).is_linear_chain());
}

#[test]
fn should_prune_low_reach_tails_with_dinkelbach_renewal_reward_and_handle_empty_or_uncertain_trees()
{
    let mut tree = DraftTree {
        token_ids: vec![10, 11, 12, 13, 14],
        parent_indices: vec![None, Some(0), Some(1), Some(2), Some(3)],
        depths: vec![0, 1, 2, 3, 4],
        reach_probabilities: vec![0.92, 0.80, 0.60, 0.08, 0.03],
    };
    let cost_model = RenewalRewardCostModel {
        base_step_cost: 10.0,
        low_row_marginal_cost: 1.5,
        high_row_marginal_cost: 2.5,
        session_token_rate: 0.0,
        maximum_admission_threshold: 0.42,
    };
    let kept = tree.prefix_for_renewal_reward(5, cost_model);
    assert_eq!(kept, 3);
    assert!((tree.expected_accepted_tokens(kept) - (1.0 + 0.92 + 0.80 + 0.60)).abs() < 1e-5);
    tree.truncate_to(kept);
    assert_eq!(tree.token_ids, vec![10, 11, 12]);

    let active_session_cost = RenewalRewardCostModel {
        session_token_rate: 0.25,
        ..cost_model
    };
    assert_eq!(
        DraftTree::default().prefix_for_renewal_reward(4, active_session_cost),
        0
    );
    let uncertain_tree = DraftTree {
        token_ids: vec![1, 2],
        parent_indices: vec![None, Some(0)],
        depths: vec![0, 1],
        reach_probabilities: vec![0.10, 0.05],
    };
    assert_eq!(
        uncertain_tree.prefix_for_renewal_reward(2, active_session_cost),
        0
    );
    assert_eq!(
        uncertain_tree.prefix_for_renewal_reward(0, active_session_cost),
        0
    );
}

#[test]
fn should_collapse_nearly_linear_trees_preserve_true_branches_and_sanitize_step_confidences() {
    let mut nearly_linear = DraftTree {
        token_ids: vec![10, 20, 30, 40, 50, 99],
        parent_indices: vec![None, Some(0), Some(1), Some(2), Some(3), Some(1)],
        depths: vec![0, 1, 2, 3, 4, 2],
        reach_probabilities: vec![0.95, 0.90, 0.85, 0.80, 0.72, 0.08],
    };
    assert!(!nearly_linear.is_linear_chain());
    assert!(nearly_linear.collapse_to_linear_chain_if_nearly_single_path());
    assert!(nearly_linear.is_linear_chain());
    assert_eq!(nearly_linear.token_ids, vec![10, 20, 30, 40, 50]);

    let mut branching = DraftTree {
        token_ids: vec![10, 11, 20, 21],
        parent_indices: vec![None, None, Some(0), Some(1)],
        depths: vec![0, 0, 1, 1],
        reach_probabilities: vec![0.52, 0.48, 0.45, 0.40],
    };
    assert!(!branching.collapse_to_linear_chain_if_nearly_single_path());
    assert_eq!(branching.token_ids.len(), 4);

    let nan_reach_tree = DraftTree {
        token_ids: vec![1, 2, 3],
        parent_indices: vec![None, Some(0), Some(1)],
        depths: vec![0, 1, 2],
        reach_probabilities: vec![0.8, 0.4, f32::NAN],
    };
    let step_confidences = nan_reach_tree.conditional_step_confidences();
    assert!((step_confidences[0] - 0.8).abs() < 1e-6);
    assert!((step_confidences[1] - 0.5).abs() < 1e-6);
    assert_eq!(step_confidences[2], 0.0);
}
