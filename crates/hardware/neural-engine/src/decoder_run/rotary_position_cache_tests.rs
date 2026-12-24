use super::RotaryPositionCache;
use crate::documents::decoder_layer::rotary_position::rotary_tables;
use crate::weights::half_precision::f32_slice_to_f16_bits;

#[test]
fn should_return_empty_slices_when_pairs_or_tokens_are_zero() {
    let mut zero_pairs = RotaryPositionCache::new(0, 10_000.0, 16);
    assert_eq!(zero_pairs.tables_fp16(0, 4), (&[][..], &[][..]));

    let mut non_empty = RotaryPositionCache::new(16, 10_000.0, 16);
    assert_eq!(non_empty.tables_fp16(10, 0), (&[][..], &[][..]));
}

#[test]
fn should_match_rotary_tables_bit_for_bit_across_single_and_multi_token_steps() {
    let pair_count = 16;
    let rotary_base = 10_000_000.0_f32;
    let mut cache = RotaryPositionCache::new(pair_count, rotary_base, 128);

    for (first_position, token_count) in [
        (0_usize, 1_usize),
        (0, 16),
        (16, 128),
        (144, 1),
        (512, 1),
        (12, 1),
        (4096, 4),
    ] {
        let expected = rotary_tables(first_position, token_count, pair_count, rotary_base);
        let expected_cos = f32_slice_to_f16_bits(&expected.cosines);
        let expected_sin = f32_slice_to_f16_bits(&expected.sines);

        let (actual_cos, actual_sin) = cache.tables_fp16(first_position, token_count);
        assert_eq!(
            actual_cos,
            &expected_cos[..],
            "cosine mismatch at pos={first_position} width={token_count}"
        );
        assert_eq!(
            actual_sin,
            &expected_sin[..],
            "sine mismatch at pos={first_position} width={token_count}"
        );
    }
}

#[test]
fn should_grow_scratch_when_step_width_exceeds_initial_hint() {
    let mut cache = RotaryPositionCache::new(8, 10_000.0, 2);
    let expected = rotary_tables(5, 16, 8, 10_000.0);
    let (actual_cos, actual_sin) = cache.tables_fp16(5, 16);
    assert_eq!(actual_cos, &f32_slice_to_f16_bits(&expected.cosines)[..]);
    assert_eq!(actual_sin, &f32_slice_to_f16_bits(&expected.sines)[..]);
}
