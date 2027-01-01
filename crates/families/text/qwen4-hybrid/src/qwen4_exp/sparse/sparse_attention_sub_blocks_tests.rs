use super::{
    causal_prefix_query_count, next_sparse_sub_block_token_count, sparse_query_block_tokens,
};

#[test]
fn should_widen_in_place_sparse_query_sub_block_only_within_products_budget() {
    // Scalar backend: past 5x budget (10,240) and within products cap -> 2048 at 16K, 1024 at 32K, 512 at 64K+.
    assert_eq!(
        sparse_query_block_tokens(true, 18_432, 2_048, 512, 4, false),
        2_048
    );
    assert_eq!(
        sparse_query_block_tokens(true, 34_816, 2_048, 512, 4, false),
        1_024
    );
    assert_eq!(
        sparse_query_block_tokens(true, 67_584, 2_048, 512, 4, false),
        512
    );
    // Scalar below 5x crossover (8,192 < 10,240) -> 512; M5 NAX above 1x budget -> 2,048.
    assert_eq!(
        sparse_query_block_tokens(true, 8_192, 2_048, 512, 4, false),
        512
    );
    assert_eq!(
        sparse_query_block_tokens(true, 4_096, 2_045, 512, 4, true),
        2_048
    );
    assert_eq!(
        sparse_query_block_tokens(true, 8_192, 2_048, 512, 4, true),
        2_048
    );
    assert_eq!(
        sparse_query_block_tokens(false, 18_432, 2_048, 512, 4, true),
        512
    );
    // Invalid compress ratio -> safe 512 default.
    assert_eq!(
        sparse_query_block_tokens(true, 18_432, 2_048, 512, 0, true),
        512
    );
}

#[test]
fn should_fold_trailing_sub_512_dense_fallback_remainder_into_penultimate_block() {
    let mut chunks = Vec::new();
    let mut remaining = 2_045;
    while remaining > 0 {
        let take = next_sparse_sub_block_token_count(remaining, 512, true);
        chunks.push(take);
        remaining -= take;
    }
    assert_eq!(chunks, vec![512, 512, 1_021]);
    assert_eq!(next_sparse_sub_block_token_count(1_024, 512, true), 512);
    assert_eq!(next_sparse_sub_block_token_count(1_023, 512, true), 1_023);
    assert_eq!(next_sparse_sub_block_token_count(509, 512, true), 509);
    assert_eq!(
        next_sparse_sub_block_token_count(2_045, 2_048, false),
        2_045
    );
    assert_eq!(
        next_sparse_sub_block_token_count(2_500, 2_048, false),
        2_048
    );
}

#[test]
fn should_split_queries_at_exact_first_sparse_block_boundary() {
    // 512 kept blocks * compress ratio 4 -> positions 0..=2050 have at most
    // 512 complete blocks; position 2051 completes block 513.
    assert_eq!(causal_prefix_query_count(0, 4096, 512, 4), 2051);
    assert_eq!(causal_prefix_query_count(2050, 10, 512, 4), 1);
    assert_eq!(causal_prefix_query_count(2051, 10, 512, 4), 0);
}

#[test]
fn should_keep_all_queries_causal_when_chunk_ends_inside_budget() {
    assert_eq!(causal_prefix_query_count(0, 2051, 512, 4), 2051);
    assert_eq!(causal_prefix_query_count(100, 500, 512, 4), 500);
}

#[test]
fn should_return_zero_causal_prefix_for_invalid_or_empty_ranges() {
    assert_eq!(causal_prefix_query_count(0, 0, 512, 4), 0);
    assert_eq!(causal_prefix_query_count(0, -5, 512, 4), 0);
    assert_eq!(causal_prefix_query_count(0, 128, 512, 0), 0);
    assert_eq!(causal_prefix_query_count(4096, 512, 512, 4), 0);
}
