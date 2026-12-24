use super::{
    SamplingParameters, conservative_fp16_lower_bound, fp16_to_ordered_i16, is_fp16_non_finite,
    sample_from_fp16_slices,
};
use crate::decoder_run::token_sampling::{SeededDraws, TokenSamplingError};
use crate::weights::half_precision::{f32_slice_to_f16_bits, f32_to_f16_bits};

#[test]
fn should_pick_global_argmax_across_multiple_fp16_slices_when_greedy() {
    let slice_zero = f32_slice_to_f16_bits(&[0.5, 2.0, -1.0]);
    let slice_one = f32_slice_to_f16_bits(&[1.5, 4.25, 3.0]);
    let mut draws = SeededDraws::from_seed(7);
    let picked = sample_from_fp16_slices(
        &[&slice_zero, &slice_one],
        SamplingParameters::greedy(),
        &mut draws,
    )
    .unwrap();
    assert_eq!(picked, 4);
}

#[test]
fn should_respect_top_k_and_top_p_when_sampling_stochastically() {
    let slice_zero = f32_slice_to_f16_bits(&[10.0, 9.5, 0.0, -5.0]);
    let slice_one = f32_slice_to_f16_bits(&[1.0, 2.0]);
    let mut draws = SeededDraws::from_seed(42);
    let parameters = SamplingParameters {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 2,
    };
    for _ in 0..32 {
        let picked =
            sample_from_fp16_slices(&[&slice_zero, &slice_one], parameters, &mut draws).unwrap();
        assert!(picked == 0 || picked == 1, "unexpected token {picked}");
    }
}

#[test]
fn should_reject_empty_slices_non_finite_logits_and_invalid_parameters() {
    let mut draws = SeededDraws::from_seed(1);
    assert_eq!(
        sample_from_fp16_slices(&[], SamplingParameters::greedy(), &mut draws),
        Err(TokenSamplingError::NoLogits)
    );
    let with_nan = [f32_to_f16_bits(1.0), 0x7e00_u16];
    assert_eq!(
        sample_from_fp16_slices(&[&with_nan], SamplingParameters::greedy(), &mut draws),
        Err(TokenSamplingError::LogitNotFinite { token_index: 1 })
    );
    let valid = f32_slice_to_f16_bits(&[1.0, 2.0]);
    let negative_temperature = SamplingParameters {
        temperature: -0.5,
        top_p: 1.0,
        top_k: 0,
    };
    assert_eq!(
        sample_from_fp16_slices(&[&valid], negative_temperature, &mut draws),
        Err(TokenSamplingError::TemperatureNotPositive { temperature: -0.5 })
    );
    let invalid_top_p = SamplingParameters {
        temperature: 0.7,
        top_p: 1.5,
        top_k: 0,
    };
    assert_eq!(
        sample_from_fp16_slices(&[&valid], invalid_top_p, &mut draws),
        Err(TokenSamplingError::InvalidTopP { top_p: 1.5 })
    );
}

#[test]
fn should_preserve_fp16_total_ordering_and_detect_non_finite_values() {
    // Positive & boundary ordering: -65504 < -1.0 < -subnormal < -0.0 == +0.0 < +subnormal < +1.0 < +65504.
    let ordered_samples = [
        0xFBFF_u16, // -65504.0
        f32_to_f16_bits(-10.5),
        f32_to_f16_bits(-1.0),
        0x8001_u16, // smallest negative subnormal
        0x8000_u16, // -0.0
        0x0000_u16, // +0.0
        0x0001_u16, // smallest positive subnormal
        f32_to_f16_bits(1.0),
        f32_to_f16_bits(10.5),
        0x7BFF_u16, // +65504.0
    ];
    for bits in ordered_samples {
        assert!(!is_fp16_non_finite(bits), "finite bits {bits:#06x} flagged");
    }
    assert_eq!(fp16_to_ordered_i16(0x8000), fp16_to_ordered_i16(0x0000));
    for pair in ordered_samples.windows(2) {
        let left = fp16_to_ordered_i16(pair[0]);
        let right = fp16_to_ordered_i16(pair[1]);
        if pair[0] == 0x8000 && pair[1] == 0x0000 {
            assert_eq!(left, right);
        } else {
            assert!(
                left < right,
                "{:#06x} ({left}) not < {:#06x} ({right})",
                pair[0],
                pair[1]
            );
        }
    }

    // Negative: +Inf, -Inf, quiet NaN, and signaling NaN are all flagged non-finite.
    for non_finite in [0x7C00_u16, 0xFC00_u16, 0x7E00_u16, 0xFE01_u16] {
        assert!(is_fp16_non_finite(non_finite), "{non_finite:#06x} missed");
    }

    // Edge: conservative lower bound never exceeds the rounded threshold.
    assert_eq!(conservative_fp16_lower_bound(-100_000.0), i16::MIN);
    assert!(conservative_fp16_lower_bound(3.5) <= fp16_to_ordered_i16(f32_to_f16_bits(3.5)));
}
