use super::{count_image_pad_tokens, next_prefill_stop_position, plan_prefill_stop_positions};

#[test]
fn should_plan_complete_pinned_partial_tail_and_terminal_prefill_stops() {
    let stops = plan_prefill_stop_positions(0, 2_500, Some(1_024), &[]);
    assert_eq!(stops, vec![1_024, 2_048, 2_499, 2_500]);
    assert_eq!(next_prefill_stop_position(0, &stops, 2_500), 1_024);
    assert_eq!(next_prefill_stop_position(1_024, &stops, 2_500), 2_048);
    assert_eq!(next_prefill_stop_position(2_048, &stops, 2_500), 2_499);
    assert_eq!(next_prefill_stop_position(2_499, &stops, 2_500), 2_500);
    assert_eq!(next_prefill_stop_position(2_500, &stops, 2_500), 2_500);

    // Restored partial tail at 2499 continuing to 3200 with a pinned offset at 2800.
    let resumed_stops =
        plan_prefill_stop_positions(2_499, 3_200, Some(1_024), &[2_048, 2_800, 3_200]);
    assert_eq!(resumed_stops, vec![2_800, 3_072, 3_199, 3_200]);

    // Boundary & negative cases: exact block multiple, 1-token prompt, disabled/zero block, empty range.
    assert_eq!(
        plan_prefill_stop_positions(0, 2_048, Some(1_024), &[]),
        vec![1_024, 2_048]
    );
    assert_eq!(plan_prefill_stop_positions(0, 1, Some(1_024), &[]), vec![1]);
    assert_eq!(
        plan_prefill_stop_positions(0, 2_500, None, &[512]),
        vec![2_500]
    );
    assert_eq!(
        plan_prefill_stop_positions(0, 2_500, Some(0), &[512]),
        vec![2_500]
    );
    assert!(plan_prefill_stop_positions(2_500, 2_500, Some(1_024), &[]).is_empty());
    assert!(plan_prefill_stop_positions(3_000, 2_500, Some(1_024), &[]).is_empty());
}

#[test]
fn should_count_image_pad_tokens_or_zero_when_unconfigured() {
    let tokens = [10, 999, 999, 999, 20, 30];
    assert_eq!(count_image_pad_tokens(&tokens[..4], Some(999)), 3);
    assert_eq!(count_image_pad_tokens(&tokens, Some(123)), 0);
    assert_eq!(count_image_pad_tokens(&tokens, None), 0);
}
