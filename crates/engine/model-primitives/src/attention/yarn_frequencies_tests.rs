use crate::attention::{
    compute_default_rope_frequency_denominators, compute_linear_rope_frequency_denominators,
    compute_yarn_mscale, compute_yarn_rope_frequency_denominators,
};

#[test]
fn should_keep_high_frequency_yarn_pairs_and_scale_low_frequency_pairs() {
    let default_denominators = compute_default_rope_frequency_denominators(500_000.0, 64)
        .expect("default denominators should exist");
    let yarn_denominators =
        compute_yarn_rope_frequency_denominators(500_000.0, 64, 8_192, 32.0, 32.0, 1.0)
            .expect("valid YaRN geometry should produce denominators");
    let blended = yarn_denominators.frequency_denominators();
    assert!((blended[0] - default_denominators[0]).abs() < 1e-5);
    let last_index = blended.len() - 1;
    let expected_scaled = default_denominators[last_index] * 32.0;
    assert!((blended[last_index] - expected_scaled).abs() <= expected_scaled * 1e-5);
}

#[test]
fn should_scale_all_linear_rope_denominators_uniformly_and_compute_yarn_mscale() {
    let default_denominators =
        compute_default_rope_frequency_denominators(1_000_000.0, 64).expect("default denominators");
    let linear_denominators =
        compute_linear_rope_frequency_denominators(1_000_000.0, 64, 4.0).expect("linear");
    for (default_val, linear_val) in default_denominators.iter().zip(linear_denominators.iter()) {
        assert!((linear_val - default_val * 4.0).abs() <= linear_val.abs() * 1e-5);
    }
    assert_eq!(compute_yarn_mscale(1.0, None, None).expect("factor=1"), 1.0);
    let expected = (0.1 * 4.0_f64.ln() + 1.0) as f32;
    assert!((compute_yarn_mscale(4.0, None, None).expect("factor=4") - expected).abs() < 1e-6);
    assert!((compute_yarn_mscale(4.0, Some(1.0), Some(1.0)).expect("ratio") - 1.0).abs() < 1e-6);
    let all_dim_only = compute_yarn_mscale(4.0, None, Some(1.0)).expect("mscale_all_dim only");
    let expected_all_dim = (1.0 / (0.1 * 1.0 * 4.0_f64.ln() + 1.0)) as f32;
    assert!((all_dim_only - expected_all_dim).abs() < 1e-6);
}

#[test]
fn should_reject_invalid_rotary_and_yarn_geometry() {
    assert!(compute_default_rope_frequency_denominators(10_000.0, 0).is_err());
    assert!(compute_default_rope_frequency_denominators(10_000.0, 7).is_err());
    assert!(compute_linear_rope_frequency_denominators(10_000.0, 64, 0.0).is_err());
    assert!(compute_linear_rope_frequency_denominators(10_000.0, 64, f64::NAN).is_err());
    assert!(compute_yarn_mscale(0.0, None, None).is_err());
    assert!(compute_yarn_mscale(4.0, Some(f64::NAN), None).is_err());
    assert!(compute_yarn_mscale(4.0, None, Some(f64::INFINITY)).is_err());
    assert!(compute_yarn_mscale(4.0, Some(-10.0), None).is_err());
    assert!(compute_yarn_rope_frequency_denominators(500_000.0, 64, 0, 32.0, 32.0, 1.0).is_err());
    assert!(
        compute_yarn_rope_frequency_denominators(500_000.0, 64, 8_192, 32.0, 1.0, 32.0).is_err()
    );
}
