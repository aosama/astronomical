use super::draft_tree_size::{
    DraftTreeTargetShape, MIXTURE_OF_EXPERTS_NODE_BUDGET, draft_tree_options_for_target,
    query_heads_per_key_value_head,
};
use engine_core::speculative_decoding::dflash_drafter::DraftTreeOptions;

fn shape(
    expert_count: u32,
    query_heads_per_key_value_head: u32,
    drafter_block_size: u32,
) -> DraftTreeTargetShape {
    DraftTreeTargetShape {
        expert_count,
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
fn should_verify_a_four_row_tree_for_a_priced_mixture_of_experts_target() {
    let priced_mixture = shape(256, 8, 16);
    let options = draft_tree_options_for_target(priced_mixture);
    assert_eq!(options.node_budget, MIXTURE_OF_EXPERTS_NODE_BUDGET);
    assert_eq!(options.node_budget + 1, 4);
}

/// The 122B's query group of 16 has no priced round, so it keeps the 35B-A3B
/// budget even though its drafter block is 16.
#[test]
fn should_keep_the_priced_budget_for_the_ornith_122b_query_group() {
    let ornith_122b = shape(256, query_heads_per_key_value_head(32, 2), 16);
    assert_eq!(ornith_122b.query_heads_per_key_value_head, 16);
    assert_eq!(
        draft_tree_options_for_target(ornith_122b).node_budget,
        MIXTURE_OF_EXPERTS_NODE_BUDGET
    );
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

/// Only the size changes: the search keeps TensorFold's scoring, so a
/// smaller tree still follows the same best paths first.
#[test]
fn should_change_only_the_node_budget_for_a_mixture_of_experts_target() {
    let options = draft_tree_options_for_target(shape(1, 6, 8));
    let default_options = DraftTreeOptions::default();
    assert_eq!(
        DraftTreeOptions {
            node_budget: default_options.node_budget,
            ..options
        },
        default_options
    );
}
