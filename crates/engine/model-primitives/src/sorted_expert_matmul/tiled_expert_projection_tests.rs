use mlx_bridge::MlxDtype;

use super::{
    SortedExpertProjectionError, TILED_WEIGHT_BITS, TiledStackShape, check_tileable,
    resolve_tiled_stack_shape, supports_width_and_group_size,
};

const VALID_DTYPES: (MlxDtype, MlxDtype, MlxDtype) =
    (MlxDtype::UInt32, MlxDtype::BFloat16, MlxDtype::BFloat16);

#[test]
fn should_accept_group_64_across_all_tiled_weight_bits_and_group_32_for_four_bit_only() {
    for weight_bits in TILED_WEIGHT_BITS {
        assert!(supports_width_and_group_size(weight_bits, 64));
        assert_eq!(
            supports_width_and_group_size(weight_bits, 32),
            weight_bits == 4
        );
    }
    assert!(!supports_width_and_group_size(4, 128));
}

#[test]
fn should_resolve_flash_next_four_bit_group_32_and_two_bit_group_64_without_ambiguity() {
    // 4-bit group-32 at K=2560 has 320 packed words and 80 scale groups.
    let flash_next_gate = resolve_tiled_stack_shape(
        &[512, 640, 320],
        &[512, 640, 80],
        &[512, 640, 80],
        VALID_DTYPES,
        2_560,
    )
    .expect("4-bit group-32 stack resolves");
    assert_eq!(
        flash_next_gate,
        TiledStackShape {
            expert_count: 512,
            output_width: 640,
            input_width: 2_560,
            weight_bits: 4,
            group_size: 32,
        }
    );

    // 2-bit group-64 at K=5120 has the exact same [E, N, 320] words and
    // [E, N, 80] groups (128 packed bits per scale group), disambiguated by K.
    let two_bit_wide = resolve_tiled_stack_shape(
        &[512, 640, 320],
        &[512, 640, 80],
        &[512, 640, 80],
        VALID_DTYPES,
        5_120,
    )
    .expect("2-bit group-64 stack resolves");
    assert_eq!(
        two_bit_wide,
        TiledStackShape {
            expert_count: 512,
            output_width: 640,
            input_width: 5_120,
            weight_bits: 2,
            group_size: 64,
        }
    );
}

#[test]
fn should_refuse_group_32_for_non_four_bit_widths_and_mismatched_metadata() {
    for unsupported_bits in [2, 5, 6, 8] {
        let packed_words = 128 * unsupported_bits / 32;
        let refusal = resolve_tiled_stack_shape(
            &[8, 64, packed_words],
            &[8, 64, 4],
            &[8, 64, 4],
            VALID_DTYPES,
            128,
        );
        assert!(matches!(
            refusal,
            Err(SortedExpertProjectionError::UnsupportedQuantization { .. })
        ));
    }

    let float32_scales_refusal = resolve_tiled_stack_shape(
        &[8, 64, 16],
        &[8, 64, 4],
        &[8, 64, 4],
        (MlxDtype::UInt32, MlxDtype::Float32, MlxDtype::BFloat16),
        128,
    );
    assert!(matches!(
        float32_scales_refusal,
        Err(SortedExpertProjectionError::UnsupportedQuantization { .. })
    ));
}

#[test]
fn should_refuse_group_32_input_width_that_does_not_fill_a_64_deep_step() {
    let three_groups_of_32 =
        resolve_tiled_stack_shape(&[8, 64, 12], &[8, 64, 3], &[8, 64, 3], VALID_DTYPES, 96)
            .expect("stack metadata is 4-bit group-32 of width 96");
    assert_eq!(three_groups_of_32.group_size, 32);
    assert!(matches!(
        check_tileable(
            three_groups_of_32.output_width * 2,
            three_groups_of_32.input_width
        ),
        Err(SortedExpertProjectionError::UnsupportedQuantization { .. })
    ));
}
