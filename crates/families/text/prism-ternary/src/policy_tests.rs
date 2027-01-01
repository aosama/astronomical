use super::{
    COMPACT_2B_TERNARY_MAX_HIDDEN_SIZE, COMPACT_4B_TERNARY_MAX_HIDDEN_SIZE,
    PRISM_COMPACT_VERIFY_WIDTHS, PRISM_LARGE_VERIFY_WIDTHS, resolve_prism_ternary_execution_policy,
};

#[test]
fn should_resolve_2b_4b_and_27b_folded_ternary_policies() {
    let tier_cases: &[(usize, usize, usize, bool, &[usize])] = &[
        (2_048, 4, 6, true, &PRISM_COMPACT_VERIFY_WIDTHS),
        (2_560, 2, 4, false, &PRISM_COMPACT_VERIFY_WIDTHS),
        (5_120, 1, 3, false, &PRISM_LARGE_VERIFY_WIDTHS),
    ];
    for &(hidden, expected_prefill, expected_decode, expected_early, expected_widths) in tier_cases
    {
        let resolved = resolve_prism_ternary_execution_policy(hidden);
        assert_eq!(resolved.prefill_layer_submission_interval, expected_prefill);
        assert_eq!(resolved.decode_layer_submission_interval, expected_decode);
        assert_eq!(resolved.enable_early_successor_submission, expected_early);
        assert_eq!(resolved.candidate_verify_widths, expected_widths);
        assert!(
            resolved.use_gated_delta_chunkwise_nax_prefill
                && resolved.use_row_exact_tree_attention
                && resolved.use_register_ordered_projections_for_draft_tree
                && resolved.use_gpu_keyed_draft_verification_sampling
                && resolved.use_two_tier_draft_shortlist
        );
    }
}

#[test]
fn should_respect_exact_2b_and_4b_hidden_size_boundaries_and_zero_edge() {
    assert_eq!(
        resolve_prism_ternary_execution_policy(COMPACT_2B_TERNARY_MAX_HIDDEN_SIZE)
            .prefill_layer_submission_interval,
        4
    );
    assert_eq!(
        resolve_prism_ternary_execution_policy(COMPACT_2B_TERNARY_MAX_HIDDEN_SIZE + 1)
            .prefill_layer_submission_interval,
        2
    );
    assert_eq!(
        resolve_prism_ternary_execution_policy(COMPACT_4B_TERNARY_MAX_HIDDEN_SIZE)
            .prefill_layer_submission_interval,
        2
    );
    assert_eq!(
        resolve_prism_ternary_execution_policy(COMPACT_4B_TERNARY_MAX_HIDDEN_SIZE + 1)
            .prefill_layer_submission_interval,
        1
    );
    assert_eq!(
        resolve_prism_ternary_execution_policy(0).in_memory_prompt_chunk_tokens,
        2_048
    );
}
