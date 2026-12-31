use super::{Qwen3_5RopeScaling, RawRopeScalingFields};

#[test]
fn should_resolve_default_linear_and_yarn_target_rope_scaling_and_distinct_signatures() {
    assert_eq!(Qwen3_5RopeScaling::Default.contract_signature(), "");
    assert_eq!(
        Qwen3_5RopeScaling::Default
            .resolve_frequencies_and_attention_scale(10_000_000.0, 64)
            .expect("default"),
        None
    );

    let linear = Qwen3_5RopeScaling::from_raw(
        "linear",
        &RawRopeScalingFields {
            factor: Some(4.0_f32.to_bits()),
            ..RawRopeScalingFields::default()
        },
        32_768,
    )
    .expect("linear parses");
    let resolved_linear = linear
        .resolve_frequencies_and_attention_scale(10_000_000.0, 64)
        .expect("linear resolves")
        .expect("non-default");
    assert_eq!(resolved_linear.frequency_denominators.len(), 32);
    assert_eq!(resolved_linear.attention_logit_scale_multiplier, 1.0);
    assert!((resolved_linear.frequency_denominators[0] - 4.0).abs() < 1e-5);

    let yarn = Qwen3_5RopeScaling::from_raw(
        "yarn",
        &RawRopeScalingFields {
            factor: Some(4.0_f32.to_bits()),
            original_max_position_embeddings: Some(32_768),
            beta_fast: Some(32.0_f32.to_bits()),
            beta_slow: Some(1.0_f32.to_bits()),
            mscale: None,
            mscale_all_dim: None,
            ..RawRopeScalingFields::default()
        },
        32_768,
    )
    .expect("yarn parses");
    let resolved_yarn = yarn
        .resolve_frequencies_and_attention_scale(10_000_000.0, 64)
        .expect("yarn resolves")
        .expect("non-default");
    assert_eq!(resolved_yarn.frequency_denominators.len(), 32);
    assert!(resolved_yarn.attention_logit_scale_multiplier > 1.0);
    assert_ne!(linear.contract_signature(), yarn.contract_signature());
    assert_ne!(yarn.contract_signature(), "");

    let factor_one_yarn = Qwen3_5RopeScaling::from_raw(
        "yarn",
        &RawRopeScalingFields {
            factor: Some(1.0_f32.to_bits()),
            original_max_position_embeddings: Some(32_768),
            mscale: None,
            mscale_all_dim: Some(1.0_f32.to_bits()),
            ..RawRopeScalingFields::default()
        },
        32_768,
    )
    .expect("factor=1 yarn with mscale_all_dim parses");
    let resolved_one = factor_one_yarn
        .resolve_frequencies_and_attention_scale(10_000_000.0, 64)
        .expect("factor=1 resolves")
        .expect("non-default");
    assert!((resolved_one.attention_logit_scale_multiplier - 1.0).abs() < 1e-6);
}

#[test]
fn should_reject_unsupported_rope_types_and_non_positive_factors() {
    assert!(
        Qwen3_5RopeScaling::from_raw("dynamic", &RawRopeScalingFields::default(), 32_768).is_err()
    );
    assert!(
        Qwen3_5RopeScaling::from_raw(
            "linear",
            &RawRopeScalingFields {
                factor: Some(0.0_f32.to_bits()),
                ..RawRopeScalingFields::default()
            },
            32_768
        )
        .is_err()
    );
    assert!(
        Qwen3_5RopeScaling::from_raw(
            "yarn",
            &RawRopeScalingFields {
                factor: Some(4.0_f32.to_bits()),
                original_max_position_embeddings: Some(0),
                ..RawRopeScalingFields::default()
            },
            0
        )
        .is_err()
    );
    assert!(
        Qwen3_5RopeScaling::from_raw(
            "yarn",
            &RawRopeScalingFields {
                factor: Some(4.0_f32.to_bits()),
                original_max_position_embeddings: Some(32_768),
                mscale: Some((-10.0_f32).to_bits()),
                ..RawRopeScalingFields::default()
            },
            32_768
        )
        .is_err()
    );
    assert!(
        Qwen3_5RopeScaling::from_raw(
            "yarn",
            &RawRopeScalingFields {
                factor: Some(4.0_f32.to_bits()),
                original_max_position_embeddings: Some(32_768),
                mscale_all_dim: Some(f32::NAN.to_bits()),
                ..RawRopeScalingFields::default()
            },
            32_768
        )
        .is_err()
    );
}
