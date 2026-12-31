use engine_core::speculative_decoding::draft_policy::{
    DraftTargetCostProfile, MAXIMUM_POLICY_VERIFY_ROWS,
};

use super::{
    COMPACT_DENSE_CANDIDATE_VERIFY_WIDTHS, DENSE_CANDIDATE_VERIFY_WIDTHS,
    MOE_CANDIDATE_VERIFY_WIDTHS, candidate_verify_widths, max_verify_rows_for_target,
    maximum_copied_nodes_for_query_group, target_cost_profile,
};

#[test]
fn should_classify_target_cost_profiles_and_candidate_verify_widths() {
    assert_eq!(target_cost_profile(0, false), DraftTargetCostProfile::Dense);
    assert_eq!(target_cost_profile(0, true), DraftTargetCostProfile::Dense);
    assert_eq!(
        target_cost_profile(256, false),
        DraftTargetCostProfile::SparseMoeResident
    );
    assert_eq!(
        target_cost_profile(256, true),
        DraftTargetCostProfile::SparseMoeStreamed
    );

    assert_eq!(
        candidate_verify_widths(256, 8),
        &MOE_CANDIDATE_VERIFY_WIDTHS
    );
    assert_eq!(
        candidate_verify_widths(0, 8),
        &COMPACT_DENSE_CANDIDATE_VERIFY_WIDTHS
    );
    assert_eq!(
        candidate_verify_widths(0, 16),
        &DENSE_CANDIDATE_VERIFY_WIDTHS
    );
}

#[test]
fn should_bound_verify_rows_and_copied_nodes_across_edge_inputs() {
    assert_eq!(max_verify_rows_for_target(Some(0), 256), 1);
    assert_eq!(
        max_verify_rows_for_target(Some(99), 0),
        MAXIMUM_POLICY_VERIFY_ROWS
    );
    assert_eq!(max_verify_rows_for_target(None, 256), 8);
    assert_eq!(
        max_verify_rows_for_target(None, 0),
        MAXIMUM_POLICY_VERIFY_ROWS
    );

    // Query group 0 falls back cleanly to group 1 (max 16 rows -> 15 copied).
    assert_eq!(maximum_copied_nodes_for_query_group(32, 0), 15);
    assert_eq!(maximum_copied_nodes_for_query_group(32, 2), 7);
    assert_eq!(maximum_copied_nodes_for_query_group(256, 1), 0);
}
