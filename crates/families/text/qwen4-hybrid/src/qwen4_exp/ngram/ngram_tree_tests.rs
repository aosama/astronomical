use super::tree_dilated_convolution_tap_indices;

#[test]
fn should_match_causal_dilated_conv_taps_on_a_linear_chain() {
    let parents = [None, Some(0), Some(1), Some(2), Some(3)];
    let taps = tree_dilated_convolution_tap_indices(&parents, 4, 3);
    assert_eq!(
        taps,
        vec![
            0, 3, 6, 9, // row 0 (depth 0)
            1, 4, 7, 10, // row 1 (depth 1)
            2, 5, 8, 11, // row 2 (depth 2)
            3, 6, 9, 12, // row 3 (depth 3): tap 2 hits row 0 (index 9)
            4, 7, 10, 13, // row 4 (depth 4): tap 2 hits row 1 (index 10)
        ]
    );
}

#[test]
fn should_isolate_sibling_branches_in_dilated_conv_taps() {
    let parents = [None, Some(0), Some(0), Some(1), Some(2), Some(3), Some(4)];
    let taps = tree_dilated_convolution_tap_indices(&parents, 4, 3);
    assert_eq!(&taps[4..8], &[1, 4, 7, 10]);
    assert_eq!(&taps[8..12], &[1, 4, 7, 11]);
    assert_eq!(&taps[20..24], &[3, 6, 9, 14]);
    assert_eq!(&taps[24..28], &[3, 6, 9, 15]);
}

#[test]
fn should_handle_empty_single_anchor_zero_window_and_deep_ancestor_only_boundaries() {
    assert!(tree_dilated_convolution_tap_indices(&[], 4, 3).is_empty());
    assert_eq!(tree_dilated_convolution_tap_indices(&[None], 1, 3), vec![0]);

    // kernel_size=3, dilation=2 -> window_length=4. At depth 4 (row 4), all 3 taps
    // [depth-4=row0, depth-2=row2, depth=row4] come from tree rows (indices 4, 6, 8).
    let deep_chain = [None, Some(0), Some(1), Some(2), Some(3)];
    let deep_taps = tree_dilated_convolution_tap_indices(&deep_chain, 3, 2);
    assert_eq!(&deep_taps[12..15], &[4, 6, 8]);
}
