use super::draft_tree::{
    DraftLattice, DraftTree, DraftTreeOptions, KeyedNoise, RenewalRewardCostModel,
    best_first_draft_tree,
};

/// A lattice of `depth` slots with `candidate_count` candidates whose ids are
/// `100 * slot + candidate`, the given logits, and no edge preference.
fn flat_lattice(depth: usize, candidate_count: usize, unary_scores: Vec<f32>) -> DraftLattice {
    let mut candidate_ids = Vec::new();
    for slot in 0..depth {
        for candidate in 0..candidate_count {
            candidate_ids.push((100 * slot + candidate) as u32);
        }
    }
    DraftLattice::without_edges(depth, candidate_count, candidate_ids, unary_scores)
}

#[test]
fn should_size_a_lattice_without_edges_for_every_parent_and_no_slot() {
    let three_slots = DraftLattice::without_edges(3, 4, vec![7; 12], vec![0.5; 12]);
    assert_eq!(three_slots.anchor_edge_scores, vec![0.0; 4]);
    assert_eq!(three_slots.edge_scores, vec![0.0; 2 * 4 * 4]);
    let no_slots = DraftLattice::without_edges(0, 4, Vec::new(), Vec::new());
    assert!(no_slots.edge_scores.is_empty());
}

fn options(node_budget: usize, children_per_node: usize) -> DraftTreeOptions {
    DraftTreeOptions {
        node_budget,
        children_per_node,
        ..DraftTreeOptions::default()
    }
}

/// Noise that strongly favours one token at one position.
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
fn should_follow_the_strongest_chain_first_and_hang_each_node_under_its_parent() {
    // Candidate 0 dominates every slot, so the first nodes form its chain.
    let lattice = flat_lattice(3, 3, vec![9.0, 0.0, 0.0, 9.0, 0.0, 0.0, 9.0, 0.0, 0.0]);
    let tree = best_first_draft_tree(&lattice, 10, &options(3, 2), None);
    assert_eq!(tree.token_ids, vec![0, 100, 200]);
    assert_eq!(tree.parent_indices, vec![None, Some(0), Some(1)]);
    assert_eq!(tree.depths, vec![0, 1, 2]);
    assert_eq!(tree.reach_probabilities.len(), 3);
    assert!(tree.reach_probabilities[0] >= tree.reach_probabilities[1]);
    assert!(tree.reach_probabilities[1] >= tree.reach_probabilities[2]);
    assert!(tree.reach_probabilities[0] > 0.9);
}

#[test]
fn should_spend_the_budget_on_siblings_when_a_slot_is_uncertain() {
    // Two equally likely first tokens and a sure second slot: both branches
    // are worth more than going deeper on one of them alone.
    let lattice = flat_lattice(2, 2, vec![0.0, 0.0, 20.0, -20.0]);
    let tree = best_first_draft_tree(&lattice, 0, &options(4, 2), None);
    assert_eq!(tree.token_ids.len(), 4);
    assert_eq!(&tree.parent_indices[..2], &[None, None]);
    assert_eq!(&tree.token_ids[..2], &[0, 1]);
}

#[test]
fn should_never_exceed_the_budget_the_children_limit_or_the_lattice_depth() {
    let lattice = flat_lattice(4, 16, vec![0.0; 64]);
    let tree = best_first_draft_tree(&lattice, 0, &options(15, 4), None);
    assert_eq!(tree.token_ids.len(), 15);
    for depth in &tree.depths {
        assert!(*depth < 4);
    }
    let mut child_counts = std::collections::HashMap::new();
    for parent_index in &tree.parent_indices {
        *child_counts.entry(*parent_index).or_insert(0) += 1;
    }
    for child_count in child_counts.values() {
        assert!(*child_count <= 4);
    }
    for (node_index, parent_index) in tree.parent_indices.iter().enumerate() {
        if let Some(parent_index) = parent_index {
            assert!(*parent_index < node_index, "a parent precedes its children");
            assert_eq!(tree.depths[*parent_index] + 1, tree.depths[node_index]);
        }
    }
}

#[test]
fn should_let_the_parents_edge_reorder_a_slots_candidates() {
    let mut lattice = flat_lattice(2, 2, vec![5.0, 0.0, 1.0, 0.0]);
    // After first-slot candidate 0, the edge strongly favours candidate 1.
    lattice.edge_scores = vec![0.0, 30.0, 0.0, 0.0];
    let tree = best_first_draft_tree(&lattice, 0, &options(2, 1), None);
    assert_eq!(tree.token_ids, vec![0, 101]);
}

#[test]
fn should_lean_toward_the_token_the_keyed_noise_favours_at_its_position() {
    let lattice = flat_lattice(1, 3, vec![4.0, 0.0, 0.0]);
    let favoured = FavouredToken {
        position: 8,
        token_id: 2,
    };
    let tree = best_first_draft_tree(&lattice, 7, &options(1, 1), Some(&favoured));
    assert_eq!(tree.token_ids, vec![2]);
    let elsewhere = FavouredToken {
        position: 9,
        token_id: 2,
    };
    let tree = best_first_draft_tree(&lattice, 7, &options(1, 1), Some(&elsewhere));
    assert_eq!(tree.token_ids, vec![0]);
}

#[test]
fn should_return_an_empty_tree_for_no_budget_or_no_slots() {
    let lattice = flat_lattice(2, 2, vec![0.0; 4]);
    assert_eq!(
        best_first_draft_tree(&lattice, 0, &options(0, 2), None),
        DraftTree::default()
    );
    let empty_lattice = flat_lattice(0, 2, Vec::new());
    assert_eq!(
        best_first_draft_tree(&empty_lattice, 0, &options(5, 2), None),
        DraftTree::default()
    );
}

#[test]
fn should_draft_a_block_as_deep_as_the_node_budget_up_to_the_longest_block() {
    use super::draft_tree::tree_block_row_count;
    assert_eq!(tree_block_row_count(15, 16), 16);
    assert_eq!(tree_block_row_count(15, 8), 8);
    assert_eq!(tree_block_row_count(40, 16), 16);
    assert_eq!(tree_block_row_count(3, 8), 4);
    assert_eq!(tree_block_row_count(0, 8), 1);
}

#[test]
fn should_select_served_longest_block_row_count_by_generation() {
    use super::draft_tree::{
        TENSORFOLD_TREE_BLOCK_ROW_COUNT, served_longest_block_row_count, tree_block_row_count,
    };
    use super::drafter_configuration::DrafterGeneration;

    // Positive & edge: DFlash2 extrapolates 8-row checkpoints to 16 rows and preserves >= 16.
    assert_eq!(
        served_longest_block_row_count(DrafterGeneration::DFlash2, 8),
        TENSORFOLD_TREE_BLOCK_ROW_COUNT
    );
    assert_eq!(
        served_longest_block_row_count(DrafterGeneration::DFlash2, 16),
        16
    );
    assert_eq!(
        served_longest_block_row_count(DrafterGeneration::DFlash2, 24),
        24
    );
    assert_eq!(
        tree_block_row_count(
            15,
            served_longest_block_row_count(DrafterGeneration::DFlash2, 8)
        ),
        16
    );
    assert_eq!(
        tree_block_row_count(
            15,
            served_longest_block_row_count(DrafterGeneration::DFlash2, 24)
        ),
        16
    );
    assert_eq!(
        tree_block_row_count(
            3,
            served_longest_block_row_count(DrafterGeneration::DFlash2, 8)
        ),
        4
    );
    // Negative / first-generation DFlash keeps its trained block length even under dense budgets.
    assert_eq!(
        served_longest_block_row_count(DrafterGeneration::DFlash, 8),
        8
    );
    assert_eq!(
        served_longest_block_row_count(DrafterGeneration::DFlash, 16),
        16
    );
    assert_eq!(
        tree_block_row_count(
            15,
            served_longest_block_row_count(DrafterGeneration::DFlash, 8)
        ),
        8
    );
    assert_eq!(
        served_longest_block_row_count(DrafterGeneration::DFlash, 0),
        0
    );
}

#[test]
fn should_prune_low_reach_tail_nodes_with_dinkelbach_renewal_reward() {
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
    assert_eq!(tree.reach_probabilities.len(), 3);
}

#[test]
fn should_handle_boundary_and_negative_dinkelbach_prefix_cases() {
    let empty_tree = DraftTree::default();
    let cost_model = RenewalRewardCostModel {
        base_step_cost: 10.0,
        low_row_marginal_cost: 1.5,
        high_row_marginal_cost: 2.5,
        session_token_rate: 0.25,
        maximum_admission_threshold: 0.42,
    };
    assert_eq!(empty_tree.prefix_for_renewal_reward(4, cost_model), 0);

    // Every draft below threshold returns 0 (verify anchor only).
    let uncertain_tree = DraftTree {
        token_ids: vec![1, 2],
        parent_indices: vec![None, Some(0)],
        depths: vec![0, 1],
        reach_probabilities: vec![0.10, 0.05],
    };
    assert_eq!(uncertain_tree.prefix_for_renewal_reward(2, cost_model), 0);
    assert_eq!(uncertain_tree.prefix_for_renewal_reward(0, cost_model), 0);
}

#[test]
fn should_collapse_nearly_single_path_tree_and_preserve_genuinely_branching_tree() {
    // 5-node primary path + 1 tiny off-path leaf (5/6 = 83.3% share, 0.08 off-path reach) -> collapses.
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
    assert_eq!(
        nearly_linear.parent_indices,
        vec![None, Some(0), Some(1), Some(2), Some(3)]
    );

    // Genuinely branching tree with substantial sibling reach must NOT collapse.
    let mut branching = DraftTree {
        token_ids: vec![10, 11, 20, 21],
        parent_indices: vec![None, None, Some(0), Some(1)],
        depths: vec![0, 0, 1, 1],
        reach_probabilities: vec![0.52, 0.48, 0.45, 0.40],
    };
    assert!(!branching.collapse_to_linear_chain_if_nearly_single_path());
    assert_eq!(branching.token_ids.len(), 4);
}

#[test]
fn should_compute_conditional_step_confidences_and_sanitize_non_finite_reaches() {
    let tree = DraftTree {
        token_ids: vec![1, 2, 3],
        parent_indices: vec![None, Some(0), Some(1)],
        depths: vec![0, 1, 2],
        reach_probabilities: vec![0.8, 0.4, f32::NAN],
    };
    let confidences = tree.conditional_step_confidences();
    assert!((confidences[0] - 0.8).abs() < 1e-6);
    assert!((confidences[1] - 0.5).abs() < 1e-6);
    assert_eq!(confidences[2], 0.0);
}

#[test]
fn should_distinguish_dense_branching_and_linear_causal_chain_profiles() {
    let dense = DraftTreeOptions::dense_branching_tree();
    assert_eq!(dense, DraftTreeOptions::default());
    assert!(!dense.is_linear_chain());
    assert_eq!(dense.children_per_node, 16);
    assert_eq!(dense.edge_weight, 0.6);
    assert_eq!(dense.noise_weight, 0.7);
    assert_eq!(dense.score_temperature, 1.5);

    let linear = DraftTreeOptions::linear_causal_chain(7);
    assert!(linear.is_linear_chain());
    assert_eq!(linear.node_budget, 7);
    assert_eq!(linear.children_per_node, 1);
    assert_eq!(linear.edge_weight, 1.0);
    assert_eq!(linear.noise_weight, 1.0);
    assert_eq!(linear.score_temperature, 1.0);

    let converted = DraftTreeOptions {
        sampling_temperature: 0.7,
        ..dense
    }
    .as_linear_causal_chain();
    assert!(converted.is_linear_chain());
    assert_eq!(converted.node_budget, 15);
    assert_eq!(converted.sampling_temperature, 0.7);
    assert_eq!(converted.edge_weight, 1.0);

    // Boundary: zero budget still identifies as a linear chain.
    let zero_budget = DraftTreeOptions::linear_causal_chain(0);
    assert!(zero_budget.is_linear_chain());
    assert_eq!(zero_budget.node_budget, 0);
}
