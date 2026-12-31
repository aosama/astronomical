use std::sync::Arc;
use std::time::Duration;

use engine_core::speculative_decoding::dflash_drafter::StaticShortlistLookup;

use super::draft_tree_round::{
    DraftSession, DraftTreeRoundStages, StageCost, context_position_matches_pending,
    pending_tap_span_is_contiguous, rows_beyond_the_context_limit,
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

#[test]
fn should_sum_round_stage_durations_with_saturation_and_preserve_shortlist_on_cooldown_clear() {
    // Positive: sums all four stage durations cleanly.
    let stages = DraftTreeRoundStages {
        draft: StageCost {
            elapsed: Duration::from_millis(3),
            blocking_evaluation_count: 1,
        },
        verify: StageCost {
            elapsed: Duration::from_millis(20),
            blocking_evaluation_count: 1,
        },
        pick: StageCost {
            elapsed: Duration::from_millis(1),
            blocking_evaluation_count: 0,
        },
        keep: StageCost {
            elapsed: Duration::from_millis(2),
            blocking_evaluation_count: 0,
        },
    };
    assert_eq!(stages.total_elapsed(), Duration::from_millis(26));
    // Boundary: default zero stages and saturating Duration::MAX overflow.
    assert_eq!(
        DraftTreeRoundStages::default().total_elapsed(),
        Duration::ZERO
    );
    let saturated = DraftTreeRoundStages {
        draft: StageCost {
            elapsed: Duration::MAX,
            blocking_evaluation_count: 0,
        },
        verify: StageCost {
            elapsed: Duration::from_secs(1),
            blocking_evaluation_count: 0,
        },
        ..DraftTreeRoundStages::default()
    };
    assert_eq!(saturated.total_elapsed(), Duration::MAX);

    // Cooldown context clear drops pending taps while preserving dynamic_shortlist.
    let mut session = DraftSession::new(42);
    let static_lookup = Arc::new(StaticShortlistLookup::from_token_ids(1024, &[1, 2, 3]));
    session.configure_dynamic_shortlist(static_lookup, &[500, 600]);
    session.note_committed_tokens(&[700]);
    session.clear_pending_and_context_preserving_shortlist();
    assert!(!session.has_pending_tap_rows());
    let dynamic_ids = session
        .dynamic_shortlist
        .as_ref()
        .expect("dynamic shortlist preserved")
        .dynamic_token_ids();
    assert_eq!(dynamic_ids, &[500, 600, 700]);
}
