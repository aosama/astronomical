use super::{
    COMPACT_DENSE_MAX_HIDDEN_SIZE, QWEN35_DENSE_COMPACT_VERIFY_WIDTHS,
    QWEN35_DENSE_LARGE_VERIFY_WIDTHS, SMALL_DENSE_MAX_HIDDEN_SIZE,
    resolve_qwen35_dense_execution_policy,
};

#[test]
fn should_resolve_small_and_large_dense_policies_for_0_8b_and_27b_geometries() {
    // Positive: Qwen3.5-0.8B (H=1024, L=24).
    let small_0_8b = resolve_qwen35_dense_execution_policy(1_024);
    assert_eq!(small_0_8b.in_memory_prompt_chunk_tokens, 2_048);
    assert_eq!(small_0_8b.prefill_layer_submission_interval, 4);
    assert_eq!(small_0_8b.decode_layer_submission_interval, 3);
    assert!(small_0_8b.enable_early_successor_submission);
    assert!(small_0_8b.use_gated_delta_chunkwise_nax_prefill);
    assert!(small_0_8b.use_causal_prefill_sdpa_d256_nax);
    assert_eq!(
        small_0_8b.candidate_verify_widths,
        &QWEN35_DENSE_COMPACT_VERIFY_WIDTHS
    );

    // Positive: Qwen3.8-27B (H=5120, L=64).
    let large_27b = resolve_qwen35_dense_execution_policy(5_120);
    assert_eq!(large_27b.in_memory_prompt_chunk_tokens, 2_048);
    assert_eq!(large_27b.prefill_layer_submission_interval, 1);
    assert_eq!(large_27b.decode_layer_submission_interval, 3);
    assert!(!large_27b.enable_early_successor_submission);
    assert!(large_27b.use_gated_delta_chunkwise_nax_prefill);
    assert!(large_27b.use_causal_prefill_sdpa_d256_nax);
    assert!(large_27b.use_row_exact_tree_attention);
    assert!(large_27b.use_register_ordered_projections_for_draft_tree);
    assert!(large_27b.use_gpu_keyed_draft_verification_sampling);
    assert!(large_27b.use_two_tier_draft_shortlist);
    assert_eq!(
        large_27b.candidate_verify_widths,
        &QWEN35_DENSE_LARGE_VERIFY_WIDTHS
    );
}

#[test]
fn should_switch_submission_intervals_and_verify_widths_at_exact_hidden_size_boundaries() {
    let at_small_ceiling = resolve_qwen35_dense_execution_policy(SMALL_DENSE_MAX_HIDDEN_SIZE);
    assert_eq!(at_small_ceiling.prefill_layer_submission_interval, 4);
    assert!(at_small_ceiling.enable_early_successor_submission);

    let above_small_ceiling =
        resolve_qwen35_dense_execution_policy(SMALL_DENSE_MAX_HIDDEN_SIZE + 1);
    assert_eq!(above_small_ceiling.prefill_layer_submission_interval, 1);
    assert_eq!(above_small_ceiling.decode_layer_submission_interval, 3);
    assert!(!above_small_ceiling.enable_early_successor_submission);
    assert_eq!(
        above_small_ceiling.candidate_verify_widths,
        &QWEN35_DENSE_COMPACT_VERIFY_WIDTHS
    );

    let below_large_width =
        resolve_qwen35_dense_execution_policy(COMPACT_DENSE_MAX_HIDDEN_SIZE - 1);
    assert_eq!(
        below_large_width.candidate_verify_widths,
        &QWEN35_DENSE_COMPACT_VERIFY_WIDTHS
    );
    let at_large_width = resolve_qwen35_dense_execution_policy(COMPACT_DENSE_MAX_HIDDEN_SIZE);
    assert_eq!(
        at_large_width.candidate_verify_widths,
        &QWEN35_DENSE_LARGE_VERIFY_WIDTHS
    );
}

#[test]
fn should_handle_degenerate_zero_hidden_size_without_panicking() {
    let degenerate = resolve_qwen35_dense_execution_policy(0);
    assert_eq!(degenerate.in_memory_prompt_chunk_tokens, 2_048);
    assert_eq!(degenerate.draft_tree_node_budget_override, None);
}
