use super::{
    most_tree_rows_an_exact_attention_call_takes,
    should_split_mlx_tree_attention_into_exact_row_groups,
    should_use_row_exact_tree_attention_at_context,
};

#[test]
fn should_split_mlx_tree_attention_only_when_projections_are_register_ordered() {
    assert!(should_split_mlx_tree_attention_into_exact_row_groups(true));
    assert!(!should_split_mlx_tree_attention_into_exact_row_groups(
        false
    ));
}

#[test]
fn should_take_five_rows_at_six_query_heads_a_key_value_head_and_four_at_eight() {
    // The dense 27B: 24 query heads over 4 key-value heads.
    assert_eq!(most_tree_rows_an_exact_attention_call_takes(24, 4), 5);
    // The 35B-A3B: 16 query heads over 2 key-value heads.
    assert_eq!(most_tree_rows_an_exact_attention_call_takes(16, 2), 4);
}

#[test]
fn should_stop_at_the_vector_kernels_eight_rows_however_few_heads_share_a_key_value_head() {
    assert_eq!(most_tree_rows_an_exact_attention_call_takes(8, 8), 8);
    assert_eq!(most_tree_rows_an_exact_attention_call_takes(8, 4), 8);
    assert_eq!(most_tree_rows_an_exact_attention_call_takes(20, 4), 6);
}

#[test]
fn should_never_take_fewer_than_one_row_for_head_counts_no_kernel_serves() {
    assert_eq!(most_tree_rows_an_exact_attention_call_takes(64, 1), 1);
    assert_eq!(most_tree_rows_an_exact_attention_call_takes(0, 0), 8);
    assert_eq!(most_tree_rows_an_exact_attention_call_takes(16, 0), 2);
}

#[test]
fn should_route_multi_group_trees_to_row_exact_attention_below_2048_context() {
    const MINIMUM_CONTEXT_TOKENS: i32 = 2_048;
    // Negative / boundary: GQA=8 (16Q/2KV) fits <= 4 rows in one MLX vector call,
    // so Q <= 4 waits until context >= 2048 unless always-row-exact is set.
    assert!(!should_use_row_exact_tree_attention_at_context(
        2_047,
        4,
        16,
        2,
        false,
        MINIMUM_CONTEXT_TOKENS,
    ));
    assert!(should_use_row_exact_tree_attention_at_context(
        MINIMUM_CONTEXT_TOKENS,
        4,
        16,
        2,
        false,
        MINIMUM_CONTEXT_TOKENS,
    ));
    assert!(should_use_row_exact_tree_attention_at_context(
        128,
        4,
        16,
        2,
        true,
        MINIMUM_CONTEXT_TOKENS,
    ));
    // Positive: Q = 5, 6, 8 at GQA=8 (and Q = 4 at GQA=16) exceed one exact
    // MLX vector call and route to row_exact_tree_attention at all contexts.
    assert!(should_use_row_exact_tree_attention_at_context(
        128,
        5,
        16,
        2,
        false,
        MINIMUM_CONTEXT_TOKENS,
    ));
    assert!(should_use_row_exact_tree_attention_at_context(
        1_024,
        6,
        16,
        2,
        false,
        MINIMUM_CONTEXT_TOKENS,
    ));
    assert!(should_use_row_exact_tree_attention_at_context(
        128,
        8,
        16,
        2,
        false,
        MINIMUM_CONTEXT_TOKENS,
    ));
    assert!(should_use_row_exact_tree_attention_at_context(
        128,
        4,
        32,
        2,
        false,
        MINIMUM_CONTEXT_TOKENS,
    ));
}
