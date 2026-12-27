//! Boundaries of the dense startup placement seed: weights under, at the
//! governor's 2% margin boundary, one byte short of that boundary, and under
//! tight/zero limits.

use crate::EnginePlacement;

use super::qwen3_5_dense_engine_placement::place_dense_weights_under_ceiling;

/// The Ornith 1.5 9B MLX 6-bit text weights, as their headers total them.
const NINE_BILLION_SIX_BIT_TEXT_WEIGHT_BYTES: u64 = 7_276_225_536;
/// The effective limit a 48 GB Mac granted the Development instance.
const DEVELOPMENT_INSTANCE_LIMIT_BYTES: u64 = 39_195_874_112;

#[test]
fn should_keep_a_dense_model_resident_when_its_weights_fit_under_the_limit() {
    let engine_placement = place_dense_weights_under_ceiling(
        NINE_BILLION_SIX_BIT_TEXT_WEIGHT_BYTES,
        DEVELOPMENT_INSTANCE_LIMIT_BYTES,
    );

    assert_eq!(engine_placement, EnginePlacement::CompleteResidencyFits);
    assert!(engine_placement.holds_whole_model());
}

#[test]
fn should_stream_a_dense_model_when_weights_equal_limit_leaving_no_governor_margin() {
    let engine_placement = place_dense_weights_under_ceiling(
        NINE_BILLION_SIX_BIT_TEXT_WEIGHT_BYTES,
        NINE_BILLION_SIX_BIT_TEXT_WEIGHT_BYTES,
    );

    let expected_margin_bytes = NINE_BILLION_SIX_BIT_TEXT_WEIGHT_BYTES / 50;
    assert_eq!(
        engine_placement,
        EnginePlacement::CompleteResidencyDoesNotFit {
            shortfall_bytes: expected_margin_bytes
        }
    );
    assert!(!engine_placement.holds_whole_model());
}

#[test]
fn should_fit_exactly_at_the_governor_margin_boundary_and_stream_one_byte_below() {
    // 10_204 - (10_204 / 50) = 10_000 exactly; 10_203 leaves 9_999 (1 byte short).
    assert_eq!(
        place_dense_weights_under_ceiling(10_000, 10_204),
        EnginePlacement::CompleteResidencyFits
    );
    assert_eq!(
        place_dense_weights_under_ceiling(10_000, 10_203),
        EnginePlacement::CompleteResidencyDoesNotFit { shortfall_bytes: 1 }
    );
}

#[test]
fn should_report_the_governor_shortfall_under_a_small_user_limit() {
    let three_gibibyte_limit_bytes = 3 * 1024 * 1024 * 1024;
    let margin_bytes = three_gibibyte_limit_bytes / 50;

    let engine_placement = place_dense_weights_under_ceiling(
        NINE_BILLION_SIX_BIT_TEXT_WEIGHT_BYTES,
        three_gibibyte_limit_bytes,
    );

    assert_eq!(
        engine_placement,
        EnginePlacement::CompleteResidencyDoesNotFit {
            shortfall_bytes: NINE_BILLION_SIX_BIT_TEXT_WEIGHT_BYTES + margin_bytes
                - three_gibibyte_limit_bytes
        }
    );
}

#[test]
fn should_stream_any_dense_weights_under_a_zero_limit() {
    let engine_placement = place_dense_weights_under_ceiling(1, 0);

    assert_eq!(
        engine_placement,
        EnginePlacement::CompleteResidencyDoesNotFit { shortfall_bytes: 1 }
    );
}

#[test]
fn should_keep_empty_dense_weights_resident_under_a_zero_limit() {
    let engine_placement = place_dense_weights_under_ceiling(0, 0);

    assert!(engine_placement.holds_whole_model());
}
