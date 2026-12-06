use super::{SamplingParameters, sample_from_fp16_slices};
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
