use super::{DraftTreeExecutionMode, select_draft_tree_execution_mode};

#[test]
fn should_select_register_ordered_mode_when_both_metal3_and_matrix_unit_kernels_pass() {
    assert_eq!(
        select_draft_tree_execution_mode(true, true),
        Some(DraftTreeExecutionMode::MatrixUnitRegisterOrdered)
    );
}

#[test]
fn should_select_mlx_layout_fallback_when_metal3_passes_without_matrix_units() {
    assert_eq!(
        select_draft_tree_execution_mode(true, false),
        Some(DraftTreeExecutionMode::MlxLayoutFallback)
    );
}

#[test]
fn should_refuse_draft_tree_preparation_when_gated_delta_tree_kernels_are_unavailable() {
    // Negative: neither Metal 3 nor matrix-unit kernels available (e.g. non-Metal
    // runtime or forced all-fallback run).
    assert_eq!(select_draft_tree_execution_mode(false, false), None);
    // Boundary: fail closed even if matrix units were marked supported without
    // the Metal 3 gated-delta tree recurrence kernels.
    assert_eq!(select_draft_tree_execution_mode(false, true), None);
}
