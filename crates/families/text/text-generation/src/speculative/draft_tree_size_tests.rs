use super::draft_tree_size::{
    COMPACT_DENSE_HIDDEN_SIZE_THRESHOLD, COMPACT_DENSE_NODE_BUDGET, DraftTreeTargetShape,
    MIXTURE_OF_EXPERTS_CHILDREN_PER_NODE, MIXTURE_OF_EXPERTS_NODE_BUDGET,
    draft_tree_options_for_target, query_heads_per_key_value_head,
};
use engine_core::speculative_decoding::dflash_drafter::DraftTreeOptions;

fn shape(
    expert_count: u32,
    query_heads_per_key_value_head: u32,
    drafter_block_size: u32,
) -> DraftTreeTargetShape {
    DraftTreeTargetShape {
        expert_count,
        hidden_size: 5_120,
        query_heads_per_key_value_head,
        drafter_block_size,
    }
}

#[test]
fn should_keep_the_default_fifteen_node_tree_for_a_dense_target() {
    let dense = shape(0, 6, 16);
    assert_eq!(
        draft_tree_options_for_target(dense),
        DraftTreeOptions::default()
    );
    assert_eq!(draft_tree_options_for_target(dense).node_budget, 15);
}

#[test]
fn should_verify_an_eight_row_linear_chain_for_a_mixture_of_experts_target() {
    let moe_35b = shape(256, 8, 16);
    let options = draft_tree_options_for_target(moe_35b);
    assert_eq!(options.node_budget, MIXTURE_OF_EXPERTS_NODE_BUDGET);
    assert_eq!(options.node_budget + 1, 8);
    assert_eq!(
        options.children_per_node,
        MIXTURE_OF_EXPERTS_CHILDREN_PER_NODE
    );
}

#[test]
fn should_verify_an_eight_row_linear_chain_for_the_ornith_122b_query_group() {
    let ornith_122b = shape(256, query_heads_per_key_value_head(32, 2), 16);
    assert_eq!(ornith_122b.query_heads_per_key_value_head, 16);
    let options = draft_tree_options_for_target(ornith_122b);
    assert_eq!(options.node_budget, MIXTURE_OF_EXPERTS_NODE_BUDGET);
    assert_eq!(options.children_per_node, 1);
}

#[test]
fn should_report_zero_query_heads_when_a_target_has_no_key_value_heads() {
    assert_eq!(query_heads_per_key_value_head(32, 0), 0);
    let unpriced = shape(1, 0, 16);
    assert_eq!(
        draft_tree_options_for_target(unpriced).node_budget,
        MIXTURE_OF_EXPERTS_NODE_BUDGET
    );
}

#[test]
fn should_not_budget_more_nodes_than_the_drafter_block_can_propose() {
    let short_block = shape(256, 8, 2);
    assert_eq!(draft_tree_options_for_target(short_block).node_budget, 1);
}

#[test]
fn should_select_linear_causal_chain_profile_for_a_mixture_of_experts_target() {
    let options = draft_tree_options_for_target(shape(1, 6, 8));
    assert_eq!(options, DraftTreeOptions::linear_causal_chain(7));
    assert_eq!(options.node_budget, 7);
    assert_eq!(options.children_per_node, 1);
    assert!(options.is_linear_chain());
}

#[test]
fn should_cap_compact_dense_targets_to_eight_verify_rows_and_preserve_large_dense_targets() {
    let compact_2b = DraftTreeTargetShape {
        hidden_size: 2_048,
        ..shape(0, 4, 8)
    };
    let compact_4b = DraftTreeTargetShape {
        hidden_size: 2_560,
        ..shape(0, 4, 16)
    };
    let boundary_9b = DraftTreeTargetShape {
        hidden_size: COMPACT_DENSE_HIDDEN_SIZE_THRESHOLD,
        ..shape(0, 4, 8)
    };
    let unspecified_hidden = DraftTreeTargetShape {
        hidden_size: 0,
        ..shape(0, 4, 8)
    };
    assert_eq!(
        draft_tree_options_for_target(compact_2b),
        DraftTreeOptions::dense_branching_tree_with_budget(COMPACT_DENSE_NODE_BUDGET)
    );
    assert_eq!(
        draft_tree_options_for_target(compact_4b),
        DraftTreeOptions::dense_branching_tree_with_budget(COMPACT_DENSE_NODE_BUDGET)
    );
    assert_eq!(
        draft_tree_options_for_target(boundary_9b),
        DraftTreeOptions::dense_branching_tree()
    );
    assert_eq!(
        draft_tree_options_for_target(unspecified_hidden),
        DraftTreeOptions::dense_branching_tree()
    );
}
