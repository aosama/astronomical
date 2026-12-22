use super::draft_tree_round::{
    context_position_matches_pending, pending_tap_span_is_contiguous, rows_beyond_the_context_limit,
};

#[test]
fn should_drop_only_the_rows_older_than_the_drafters_window() {
    assert_eq!(rows_beyond_the_context_limit(4_095, Some(2_047)), 2_048);
    assert_eq!(rows_beyond_the_context_limit(2_048, Some(2_047)), 1);
}

#[test]
fn should_keep_every_row_that_fits_the_window() {
    assert_eq!(rows_beyond_the_context_limit(2_047, Some(2_047)), 0);
    assert_eq!(rows_beyond_the_context_limit(1, Some(2_047)), 0);
    assert_eq!(rows_beyond_the_context_limit(0, Some(2_047)), 0);
}

#[test]
fn should_keep_every_row_for_a_drafter_that_attends_to_its_whole_context() {
    assert_eq!(rows_beyond_the_context_limit(1_000_000, None), 0);
}

#[test]
fn should_treat_only_adjacent_non_negative_tap_spans_as_contiguous() {
    // Positive: adjacent multi-row and single-row commit spans continue seamlessly.
    assert!(pending_tap_span_is_contiguous(0, 2_047, 2_047));
    assert!(pending_tap_span_is_contiguous(2_049, 2_047, 4_096));
    assert!(pending_tap_span_is_contiguous(4_096, 1, 4_097));
    // Edge: zero-length spans and non-overflowing i32::MAX boundary.
    assert!(pending_tap_span_is_contiguous(0, 0, 0));
    assert!(pending_tap_span_is_contiguous(100, 0, 100));
    assert!(!pending_tap_span_is_contiguous(100, 0, 101));
    assert!(pending_tap_span_is_contiguous(i32::MAX - 1, 1, i32::MAX));
    // Negative: gap, overlap, negative position/row count, and i32 overflow.
    assert!(!pending_tap_span_is_contiguous(2_049, 2_047, 6_144));
    assert!(!pending_tap_span_is_contiguous(2_049, 2_047, 4_095));
    assert!(!pending_tap_span_is_contiguous(-5, 5, 0));
    assert!(!pending_tap_span_is_contiguous(10, -2, 8));
    assert!(!pending_tap_span_is_contiguous(-10, 3, -7));
    assert!(!pending_tap_span_is_contiguous(i32::MAX, 1, i32::MIN));
}

#[test]
fn should_detect_when_drafter_context_position_matches_pending_taps() {
    assert!(context_position_matches_pending(0, 0));
    assert!(context_position_matches_pending(8_140, 8_140));
    assert!(!context_position_matches_pending(8_140, 8_141));
    assert!(!context_position_matches_pending(8_140, 6_093));
    assert!(!context_position_matches_pending(-1, -1));
}
