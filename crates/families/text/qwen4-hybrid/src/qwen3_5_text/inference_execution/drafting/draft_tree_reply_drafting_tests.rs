//! Unit tests for multi-stretch DFlash2 prompt-tap retention bounds (`#3641`).

use super::{
    MAX_MULTI_STRETCH_PROMPT_TAP_ROWS, STREAMED_DRAFT_TAP_ROW_LIMIT,
    effective_multi_stretch_prompt_tap_limit, minimum_kept_prompt_tap_position,
    stretch_intersects_prompt_tap_window,
};

#[test]
fn should_bound_multi_stretch_prompt_taps_while_preserving_smaller_sliding_windows() {
    // Positive: full-attention DFlash2 (`None`) caps at `2 * STREAMED_DRAFT_TAP_ROW_LIMIT` (8,192)
    // so 5K prompts keep token-0 attention sinks while 140K prompts never buffer 7 GB of taps.
    assert_eq!(
        MAX_MULTI_STRETCH_PROMPT_TAP_ROWS,
        (STREAMED_DRAFT_TAP_ROW_LIMIT * 2) as i32
    );
    assert_eq!(effective_multi_stretch_prompt_tap_limit(None), 8_192);

    // Boundary: tighter positive sliding-window limits pass through unchanged; larger ones clamp.
    assert_eq!(effective_multi_stretch_prompt_tap_limit(Some(2_048)), 2_048);
    assert_eq!(effective_multi_stretch_prompt_tap_limit(Some(8_192)), 8_192);
    assert_eq!(
        effective_multi_stretch_prompt_tap_limit(Some(32_768)),
        8_192
    );

    // Negative: non-positive values fall back safely to the bounded 8,192-row ceiling.
    assert_eq!(effective_multi_stretch_prompt_tap_limit(Some(0)), 8_192);
    assert_eq!(effective_multi_stretch_prompt_tap_limit(Some(-16)), 8_192);
}

#[test]
fn should_gate_out_of_window_prompt_stretches_against_retention_horizon() {
    // Positive: 10,000-token prompt with 2,047-row sliding-window horizon -> minimum position 7,953.
    let horizon = 2_047;
    assert_eq!(
        minimum_kept_prompt_tap_position(0, 0, 10_000, horizon),
        7_953
    );
    assert!(!stretch_intersects_prompt_tap_window(0, 0, 4_096, 7_953));
    assert!(stretch_intersects_prompt_tap_window(
        4_096, 4_096, 8_192, 7_953
    ));
    assert!(stretch_intersects_prompt_tap_window(
        8_192, 8_192, 10_000, 7_953
    ));

    // Boundary: exact stretch boundary equal to minimum_kept_position does not intersect;
    // prompt shorter than horizon starts at position 0.
    assert!(!stretch_intersects_prompt_tap_window(0, 0, 7_953, 7_953));
    assert!(stretch_intersects_prompt_tap_window(0, 0, 7_954, 7_953));
    assert_eq!(minimum_kept_prompt_tap_position(0, 0, 5_000, 8_192), 0);

    // Negative: empty stretch never intersects, and non-positive horizon clamps to >= 1.
    assert!(!stretch_intersects_prompt_tap_window(0, 4_096, 4_096, 0));
    assert_eq!(minimum_kept_prompt_tap_position(0, 0, 100, 0), 99);
}
