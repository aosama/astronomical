//! Real Apple Neural Engine silicon exactness test for multi-turn /
//! `astro_ssd_prompt_cache` drafter KV prefix rewind (issue #3551).

use super::tests::{
    compile_and_load_synthetic_drafter, deterministic_vector, slice_tap_columns_fp16,
    synthetic_drafter_shape, synthetic_drafter_weights,
};
use crate::weights::half_precision::f32_slice_to_f16_bits;

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Apple Neural Engine on macOS"
)]
fn should_rewind_drafter_kv_to_restored_prefix_with_bit_exact_ane_outputs() {
    let shape = synthetic_drafter_shape(1024, 160, 64);
    let weights = synthetic_drafter_weights(&shape);
    let (_temp_dir, mut runner) = compile_and_load_synthetic_drafter(&shape, &weights);

    let (hidden, restored_len, turn1_extra, turn2_suffix) =
        (shape.hidden_size, 39_usize, 18_usize, 1_usize);
    let max_len = restored_len + turn1_extra;
    let all_taps_f32: Vec<Vec<f32>> = (0..shape.target_tap_count)
        .map(|tap| deterministic_vector(hidden * max_len, 1400 + tap as u64, 0.0, 0.5))
        .collect();
    let block_embeddings_fp16 = f32_slice_to_f16_bits(&deterministic_vector(
        hidden * shape.block_size,
        1450,
        0.0,
        0.5,
    ));
    let turn1_tokens: Vec<u32> = (1000..1000 + max_len as u32).collect();

    // Baseline reference: fresh ingest of restored prefix (0..39) + 1 suffix token (pos 39).
    let turn2_total = restored_len + turn2_suffix;
    let full_turn2_taps = slice_tap_columns_fp16(&all_taps_f32, hidden, max_len, 0, turn2_total);
    let full_turn2_refs: Vec<&[u16]> = full_turn2_taps.iter().map(Vec::as_slice).collect();
    runner.reset(0).expect("baseline reset");
    runner
        .ingest_context_taps(&full_turn2_refs, turn2_total)
        .expect("baseline ingest");
    let baseline_selector = runner
        .draft_round_zero_copy(&[], 0, &block_embeddings_fp16)
        .expect("baseline draft")
        .to_vec();

    // Turn 1: ingest 39 prompt tokens + 18 generated tokens (`0..57`) with token tracking.
    let turn1_taps = slice_tap_columns_fp16(&all_taps_f32, hidden, max_len, 0, max_len);
    let turn1_refs: Vec<&[u16]> = turn1_taps.iter().map(Vec::as_slice).collect();
    runner
        .reset_with_prefix(&[])
        .expect("turn1 reset_with_prefix");
    runner
        .ingest_context_taps_with_tokens(&turn1_refs, &turn1_tokens)
        .expect("turn1 ingest");
    let _ = runner
        .draft_round_zero_copy_with_tokens(&[], &[], &block_embeddings_fp16)
        .expect("turn1 draft");
    assert_eq!(runner.next_context_position(), max_len);

    // Negative check: mismatched prefix does NOT rewind.
    let mut wrong_prefix = turn1_tokens[..restored_len].to_vec();
    wrong_prefix[5] = 999_999;
    assert!(!runner.rewind_to_matching_prefix(&wrong_prefix));
    assert_eq!(runner.next_context_position(), max_len);

    // Positive check: rewind from 57 -> 39 in 0 ANE dispatches, then pass the single
    // uncached suffix token (pos 39) straight into `draft_round_zero_copy_with_tokens`.
    assert!(runner.rewind_to_matching_prefix(&turn1_tokens[..restored_len]));
    assert_eq!(runner.next_context_position(), restored_len);
    assert_eq!(runner.write_cursor(), restored_len);
    let suffix_taps =
        slice_tap_columns_fp16(&all_taps_f32, hidden, max_len, restored_len, turn2_suffix);
    let suffix_refs: Vec<&[u16]> = suffix_taps.iter().map(Vec::as_slice).collect();
    let rewound_selector = runner
        .draft_round_zero_copy_with_tokens(
            &suffix_refs,
            &[turn1_tokens[restored_len]],
            &block_embeddings_fp16,
        )
        .expect("rewound draft")
        .to_vec();
    assert_eq!(rewound_selector, baseline_selector);
}
