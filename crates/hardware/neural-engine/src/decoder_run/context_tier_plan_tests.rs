use super::{ContextTierLayout, largest_fitting_width};
use crate::decoder_run::run_error::DecoderRunError;

#[test]
fn should_validate_single_and_multi_tier_context_layouts() {
    let single = ContextTierLayout::single_tier(8_192).unwrap();
    assert_eq!(single.bank_slots(), 8_192);
    assert_eq!(single.max_context_slots(), 8_192);
    assert_eq!(single.max_archive_banks(), 0);

    let tiered = ContextTierLayout::new(8_192, vec![8_192, 16_384, 32_768, 65_536, 131_072])
        .expect("power-of-two tier ladder should validate");
    assert_eq!(tiered.bank_slots(), 8_192);
    assert_eq!(tiered.base_tier_slots(), 8_192);
    assert_eq!(tiered.max_context_slots(), 131_072);
    assert_eq!(tiered.max_archive_banks(), 15);
    assert_eq!(tiered.archive_banks_for_tier(8_192), 0);
    assert_eq!(tiered.archive_banks_for_tier(16_384), 1);
    assert_eq!(tiered.archive_banks_for_tier(32_768), 3);
    assert_eq!(tiered.archive_banks_for_tier(65_536), 7);
    assert_eq!(tiered.archive_banks_for_tier(131_072), 15);
}

#[test]
fn should_reject_invalid_context_tier_layouts() {
    assert!(matches!(
        ContextTierLayout::new(0, vec![8_192]),
        Err(DecoderRunError::InvalidContextTierLayout { .. })
    ));
    assert!(matches!(
        ContextTierLayout::new(8_192, vec![]),
        Err(DecoderRunError::InvalidContextTierLayout { .. })
    ));
    assert!(matches!(
        ContextTierLayout::new(8_192, vec![16_384, 32_768]),
        Err(DecoderRunError::InvalidContextTierLayout { .. })
    ));
    assert!(matches!(
        ContextTierLayout::new(8_192, vec![8_192, 8_192]),
        Err(DecoderRunError::InvalidContextTierLayout { .. })
    ));
    assert!(matches!(
        ContextTierLayout::new(8_192, vec![8_192, 12_000]),
        Err(DecoderRunError::InvalidContextTierLayout { .. })
    ));
}

#[test]
fn should_map_archive_counts_and_token_counts_to_exact_tiers_at_boundaries() {
    let layout =
        ContextTierLayout::new(8_192, vec![8_192, 16_384, 32_768, 65_536, 131_072]).unwrap();
    assert_eq!(layout.tier_for_filled_archives(0), 8_192);
    assert_eq!(layout.tier_for_filled_archives(1), 16_384);
    assert_eq!(layout.tier_for_filled_archives(2), 32_768);
    assert_eq!(layout.tier_for_filled_archives(3), 32_768);
    assert_eq!(layout.tier_for_filled_archives(4), 65_536);
    assert_eq!(layout.tier_for_filled_archives(7), 65_536);
    assert_eq!(layout.tier_for_filled_archives(8), 131_072);
    assert_eq!(layout.tier_for_filled_archives(15), 131_072);

    assert_eq!(layout.tier_for_token_count(0), 8_192);
    assert_eq!(layout.tier_for_token_count(1), 8_192);
    assert_eq!(layout.tier_for_token_count(8_192), 8_192);
    assert_eq!(layout.tier_for_token_count(8_193), 16_384);
    assert_eq!(layout.tier_for_token_count(32_768), 32_768);
    assert_eq!(layout.tier_for_token_count(32_769), 65_536);
    assert_eq!(layout.tier_for_token_count(65_536), 65_536);
    assert_eq!(layout.tier_for_token_count(65_537), 131_072);
    assert_eq!(layout.tier_for_token_count(200_000), 131_072);

    let floor_16k = layout
        .clone()
        .with_floor_tier_slots(16_384)
        .expect("16K floor tier should validate");
    assert_eq!(floor_16k.floor_tier_slots(), 16_384);
    assert_eq!(floor_16k.tier_for_filled_archives(0), 16_384);
    assert_eq!(floor_16k.tier_for_filled_archives(1), 16_384);
    assert_eq!(floor_16k.tier_for_filled_archives(2), 32_768);
    assert_eq!(floor_16k.tier_for_token_count(611), 16_384);
    assert_eq!(floor_16k.tier_for_token_count(12_792), 16_384);
    assert_eq!(floor_16k.tier_for_token_count(16_385), 32_768);
    assert_eq!(
        floor_16k.required_buckets_for_prompt(&[128, 32, 1], 12_064),
        vec![(16_384, 128), (16_384, 32), (16_384, 1)]
    );
    // Negative case: floor tier not in `tiers_ascending`.
    assert!(matches!(
        layout.with_floor_tier_slots(12_288),
        Err(DecoderRunError::InvalidContextTierLayout { .. })
    ));
}

#[test]
fn should_clamp_prefill_step_width_to_active_bank_boundary() {
    let layout = ContextTierLayout::new(8_192, vec![8_192, 16_384]).unwrap();
    let widths = [128, 32, 1];
    assert_eq!(layout.next_prefill_step_width(&widths, 0, 500), 128);
    // Only 32 slots remain before bank rollover at 8,192.
    assert_eq!(layout.next_prefill_step_width(&widths, 8_160, 500), 32);
    // Only 15 slots remain before bank rollover at 8,192.
    assert_eq!(layout.next_prefill_step_width(&widths, 8_177, 500), 1);
    // Zero remaining tokens or an already-full active bank must never advance.
    assert_eq!(layout.next_prefill_step_width(&widths, 0, 0), 0);
    assert_eq!(layout.next_prefill_step_width(&widths, 8_192, 500), 0);
    assert_eq!(largest_fitting_width(&[128, 64, 16, 1], 0), 0);
    assert_eq!(largest_fitting_width(&[128, 64, 16, 1], 127), 64);
}

#[test]
fn should_plan_minimal_progressive_tier_buckets_for_short_boundary_and_long_prompts() {
    let layout =
        ContextTierLayout::new(8_192, vec![8_192, 16_384, 32_768, 65_536, 131_072]).unwrap();
    let widths = [128, 32, 1];

    // Short prompt: strictly base tier, never compiles >8K tiers.
    // 5,000 = 39 * 128 + 8 (no width-32 step); 5,032 = 39 * 128 + 32 + 8.
    assert_eq!(
        layout.required_buckets_for_prompt(&widths, 5_000),
        vec![(8_192, 128), (8_192, 1)]
    );
    assert_eq!(
        layout.required_buckets_for_prompt(&widths, 5_032),
        vec![(8_192, 128), (8_192, 32), (8_192, 1)]
    );

    // Exact 8,192-token prompt: prefill runs in 8K, first decode token runs in 16K!
    assert_eq!(
        layout.required_buckets_for_prompt(&widths, 8_192),
        vec![(8_192, 128), (16_384, 1)]
    );

    // 30,000-token prompt: intermediate 8K & 16K banks only need width 128;
    // tail widths 32 and 1 only compile on the final 32K tier.
    assert_eq!(
        layout.required_buckets_for_prompt(&widths, 30_000),
        vec![
            (8_192, 128),
            (16_384, 128),
            (32_768, 128),
            (32_768, 32),
            (32_768, 1),
        ]
    );

    // 100,000-token prompt: spans 8K -> 16K -> 32K -> 64K -> 128K cleanly.
    assert_eq!(
        layout.required_buckets_for_prompt(&widths, 100_000),
        vec![
            (8_192, 128),
            (16_384, 128),
            (32_768, 128),
            (65_536, 128),
            (131_072, 128),
            (131_072, 32),
            (131_072, 1),
        ]
    );

    // Boundary cases: empty prompt needs only base reply_1; exact full 128K
    // prompt fills every tier with width 128 and prepares 128K reply_1.
    assert_eq!(
        layout.required_buckets_for_prompt(&widths, 0),
        vec![(8_192, 1)]
    );
    assert_eq!(
        layout.required_buckets_for_prompt(&widths, 131_072),
        vec![
            (8_192, 128),
            (16_384, 128),
            (32_768, 128),
            (65_536, 128),
            (131_072, 128),
            (131_072, 1),
        ]
    );
}

#[test]
fn should_plan_restored_prompt_buckets_skipping_lower_tiers_and_honoring_cache_stops() {
    let layout =
        ContextTierLayout::new(8_192, vec![8_192, 16_384, 32_768, 65_536, 131_072]).unwrap();
    let widths = [128, 32, 1];

    // Bank coordinates match rollover semantics across exact boundaries and max context.
    assert_eq!(layout.position_to_bank_coordinates(0), (0, 0));
    assert_eq!(layout.position_to_bank_coordinates(8_191), (0, 8_191));
    assert_eq!(layout.position_to_bank_coordinates(8_192), (1, 0));
    assert_eq!(layout.position_to_bank_coordinates(31_617), (3, 7_041));
    assert_eq!(layout.position_to_bank_coordinates(131_072), (15, 8_192));

    // Restoring 31,617 of 32,100 tokens only compiles 32K buckets — never 8K or 16K.
    assert_eq!(
        layout.required_buckets_for_prompt_stops(&widths, 31_617, &[31_744, 32_099, 32_100]),
        vec![(32_768, 32), (32_768, 1), (32_768, 128)]
    );

    // Exact bank-boundary restore (8,192 -> 8,250) skips the 8K tier entirely.
    assert_eq!(
        layout.required_buckets_for_prompt_stops(&widths, 8_192, &[8_249, 8_250]),
        vec![(16_384, 32), (16_384, 1)]
    );

    // Non-advancing stop list still prepares the single-token bucket for the start position.
    assert_eq!(
        layout.required_buckets_for_prompt_stops(&widths, 16_384, &[10_000]),
        vec![(32_768, 1)]
    );
}
