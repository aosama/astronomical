use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    AttentionMaskKey, DrafterAttentionMaskMemo, MAXIMUM_MEMOIZED_ATTENTION_MASKS,
    build_device_additive_mask,
};
use crate::speculative_decoding::dflash_drafter::block_attention_mask::block_attention_visibility;

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_host_block_attention_visibility_across_all_mask_modes() {
    let runtime = MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 128 * 1024 * 1024).expect("limits"),
    )
    .expect("runtime");
    let cases = [
        (0, 16, None, false, 8),
        (0, 8, Some(4), true, 8),
        (12, 16, Some(10), false, 8),
        (12, 16, Some(10), true, 8),
        (5, 4, None, true, 8),
    ];
    for (kept, block, sliding_window, block_is_causal, trained) in cases {
        let gpu_mask = build_device_additive_mask(
            &runtime,
            AttentionMaskKey {
                kept_row_count: kept,
                block_row_count: block,
                sliding_window,
                block_is_causal,
                trained_block_row_count: trained,
                dtype: MlxDtype::Float32,
            },
        )
        .expect("gpu mask");
        let gpu_values = gpu_mask.to_vec_f32().expect("read mask");
        let host_visible =
            block_attention_visibility(kept, block, sliding_window, block_is_causal, trained);
        let expected: Vec<f32> = host_visible
            .into_iter()
            .map(|is_visible| if is_visible { 0.0 } else { f32::NEG_INFINITY })
            .collect();
        assert_eq!(
            gpu_values, expected,
            "mask mismatch for kept={kept}, block={block}"
        );
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_reuse_memoized_drafter_masks_and_evict_oldest_beyond_capacity() {
    let runtime = MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 128 * 1024 * 1024).expect("limits"),
    )
    .expect("runtime");
    let mut memo = DrafterAttentionMaskMemo::new();
    assert_eq!(memo.payload_byte_count(), 0);
    let steady_key = AttentionMaskKey {
        kept_row_count: 2_047,
        block_row_count: 8,
        sliding_window: Some(2_048),
        block_is_causal: false,
        trained_block_row_count: 8,
        dtype: MlxDtype::BFloat16,
    };
    let first = memo
        .get_or_build(&runtime, steady_key)
        .expect("first build");
    let bytes_after_one = memo.payload_byte_count();
    assert!(bytes_after_one > 0);
    // Positive: steady-state repeat reuses existing entry without growing.
    let second = memo.get_or_build(&runtime, steady_key).expect("cached hit");
    assert_eq!(memo.entries.len(), 1);
    assert_eq!(memo.payload_byte_count(), bytes_after_one);
    assert_eq!(first.shape(), second.shape());

    // Boundary: inserting more than MAXIMUM_MEMOIZED_ATTENTION_MASKS caps entry count.
    for offset in 0..(MAXIMUM_MEMOIZED_ATTENTION_MASKS as i32 + 3) {
        let distinct_key = AttentionMaskKey {
            kept_row_count: 100 + offset,
            ..steady_key
        };
        let _ = memo.get_or_build(&runtime, distinct_key).expect("distinct");
    }
    assert_eq!(memo.entries.len(), MAXIMUM_MEMOIZED_ATTENTION_MASKS);
}
