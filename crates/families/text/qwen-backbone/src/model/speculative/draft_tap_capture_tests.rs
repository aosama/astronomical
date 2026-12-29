//! Taps are kept only when asked for, in the drafter's order, newest rows
//! first to stay, and a tap that fell short yields nothing.

use mlx_bridge::MlxArray;
use serial_test::file_serial;

use super::DraftTapCapture;
use crate::model::in_graph_route_lookup::in_graph_route_lookup_tests::test_runtime;

/// `[1, rows, 1]` rows whose values are `marker`, so a test can tell which
/// span and which layer an array came from.
fn span_rows(marker: u32, row_count: usize) -> MlxArray {
    MlxArray::from_u32(&vec![marker; row_count], &[1, row_count as i32, 1])
        .expect("a span's rows upload")
}

fn markers(span_rows: &[MlxArray]) -> Vec<u32> {
    let mut span_markers = Vec::with_capacity(span_rows.len());
    for rows in span_rows {
        span_markers.push(rows.to_vec_u32().expect("readable")[0]);
    }
    span_markers
}

fn assert_tap_ordering_window_trimming_and_span_replacement() {
    let capture = DraftTapCapture::default();
    capture.begin(&[5, 2], 1_000);
    for layer_index in 0..8 {
        capture.keep_layer_rows(layer_index, 30, &span_rows(layer_index as u32, 4));
    }
    let taps = capture.take().expect("both requested layers ran");
    assert_eq!(taps.first_position, 30);
    assert_eq!(markers(&taps.span_rows_by_tap[0]), vec![5]);
    assert_eq!(markers(&taps.span_rows_by_tap[1]), vec![2]);
    assert!(capture.take().is_none());

    let multi_span = DraftTapCapture::default();
    multi_span.begin(&[1, 3], 1_000);
    for layer_index in 0..4 {
        for (span_index, first_position) in [0, 8, 16].into_iter().enumerate() {
            let marker = (layer_index * 10 + span_index) as u32;
            multi_span.keep_layer_rows(layer_index, first_position, &span_rows(marker, 8));
        }
    }
    let multi_taps = multi_span.take().expect("every span of both taps ran");
    assert_eq!(multi_taps.first_position, 0);
    assert_eq!(markers(&multi_taps.span_rows_by_tap[0]), vec![10, 11, 12]);
    assert_eq!(markers(&multi_taps.span_rows_by_tap[1]), vec![30, 31, 32]);

    let bounded = DraftTapCapture::default();
    bounded.begin(&[0], 12);
    for (span_index, first_position) in [0, 8, 16, 24].into_iter().enumerate() {
        bounded.keep_layer_rows(0, first_position, &span_rows(span_index as u32, 8));
    }
    let bounded_taps = bounded.take().expect("the tap ran");
    assert_eq!(bounded_taps.first_position, 16);
    assert_eq!(markers(&bounded_taps.span_rows_by_tap[0]), vec![2, 3]);

    let rerun = DraftTapCapture::default();
    rerun.begin(&[0], 1_000);
    for (pos, marker) in [(0, 1), (8, 2), (16, 3), (8, 7), (16, 9)] {
        rerun.keep_layer_rows(0, pos, &span_rows(marker, 8));
    }
    assert_eq!(
        markers(&rerun.take().unwrap().span_rows_by_tap[0]),
        vec![1, 7, 9]
    );
}

fn assert_tap_refusals_overlap_and_clear(runtime: &runtime_integration::MlxRuntime) {
    let unasked = DraftTapCapture::default();
    unasked.keep_layer_rows(3, 0, &span_rows(3, 4));
    assert!(unasked.take().is_none());

    let never_ran = DraftTapCapture::default();
    never_ran.begin(&[1, 40], 1_000);
    never_ran.keep_layer_rows(1, 0, &span_rows(1, 4));
    assert!(never_ran.take().is_none());

    let fell_short = DraftTapCapture::default();
    fell_short.begin(&[1, 2], 1_000);
    fell_short.keep_layer_rows(1, 0, &span_rows(1, 4));
    fell_short.keep_layer_rows(1, 4, &span_rows(1, 4));
    fell_short.keep_layer_rows(2, 0, &span_rows(2, 4));
    assert!(fell_short.take().is_none());

    let overlap = DraftTapCapture::default();
    overlap.begin(&[5, 2], 1_000);
    for (layer_id, expected_fire) in [(0, false), (2, false), (4, false), (5, true), (6, false)] {
        assert_eq!(
            overlap.keep_layer_rows_and_overlap_taps(
                runtime,
                layer_id,
                16,
                &span_rows(layer_id as u32, 4)
            ),
            expected_fire
        );
    }
    let overlapped_taps = overlap.take().expect("both requested taps ran");
    assert_eq!(markers(&overlapped_taps.span_rows_by_tap[0]), vec![5]);
    assert_eq!(markers(&overlapped_taps.span_rows_by_tap[1]), vec![2]);

    let incomplete = DraftTapCapture::default();
    incomplete.begin(&[2, 5], 1_000);
    assert!(!incomplete.keep_layer_rows_and_overlap_taps(runtime, 5, 0, &span_rows(5, 4)));

    let cleared = DraftTapCapture::default();
    assert_eq!(cleared.live_payload_bytes(), 0);
    cleared.clear();
    cleared.begin(&[1, 3], 1_000);
    cleared.keep_layer_rows(1, 0, &span_rows(1, 8));
    cleared.keep_layer_rows(3, 0, &span_rows(3, 8));
    assert_eq!(cleared.live_payload_bytes(), 2 * 8 * 4);
    cleared.clear();
    assert_eq!(cleared.live_payload_bytes(), 0);
    assert!(!cleared.wants_layer(1) && cleared.take().is_none());
    cleared.keep_layer_rows(1, 8, &span_rows(9, 8));
    assert!(cleared.take().is_none());
    cleared.begin(&[2], 1_000);
    cleared.keep_layer_rows(2, 0, &span_rows(2, 4));
    assert_eq!(
        markers(&cleared.take().unwrap().span_rows_by_tap[0]),
        vec![2]
    );
}

#[test]
fn should_report_requested_capture_layers_only_while_capture_is_active() {
    let capture = DraftTapCapture::default();
    assert!(!capture.wants_layer(0));
    assert!(!capture.wants_layer(40));

    capture.begin(&[-1, 0, 40], 1_000);
    assert!(capture.wants_layer(0));
    assert!(capture.wants_layer(40));
    assert!(!capture.wants_layer(1));
    assert!(!capture.wants_layer(39));

    let _ = capture.take();
    assert!(!capture.wants_layer(0));
    assert!(!capture.wants_layer(40));
}

#[test]
#[file_serial]
fn should_capture_ordered_spans_overlap_highest_tap_clear_cleanly_and_drop_incomplete_taps() {
    let runtime = test_runtime();
    assert_tap_ordering_window_trimming_and_span_replacement();
    assert_tap_refusals_overlap_and_clear(&runtime);
}
