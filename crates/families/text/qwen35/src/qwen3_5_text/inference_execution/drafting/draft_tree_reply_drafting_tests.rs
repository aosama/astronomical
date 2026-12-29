//! Unit tests for multi-stretch DFlash2 prompt-tap retention bounds (`#3641`).

use super::{
    MAX_MULTI_STRETCH_PROMPT_TAP_ROWS, STREAMED_DRAFT_TAP_ROW_LIMIT,
    effective_multi_stretch_prompt_tap_limit,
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
