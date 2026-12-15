#[test]
fn should_use_temperature_top_p_and_top_k_from_model_generation_configuration() {
    let model_generation_configuration = br#"{
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20
    }"#;

    let model_sampler_configuration =
        super::discover_sampler_config(Some(model_generation_configuration));

    assert_eq!(model_sampler_configuration.temperature_thousandths, 600);
    assert_eq!(model_sampler_configuration.top_p_thousandths, 950);
    assert_eq!(model_sampler_configuration.model_top_k, 20);
}

#[test]
fn should_use_product_sampling_defaults_only_when_the_model_has_no_generation_configuration() {
    let model_sampler_configuration = super::discover_sampler_config(None);

    assert_eq!(model_sampler_configuration.temperature_thousandths, 1_000);
    assert_eq!(model_sampler_configuration.top_p_thousandths, 950);
    assert_eq!(model_sampler_configuration.model_top_k, 20);
}

#[test]
fn should_preserve_a_model_declared_zero_temperature() {
    // A zero value is a model policy, not a missing field. This protects real-artifact
    // acceptance from silently changing a deterministic model into randomized sampling.
    let model_generation_configuration = br#"{"temperature": 0, "top_p": 0.9, "top_k": 40}"#;

    let model_sampler_configuration =
        super::discover_sampler_config(Some(model_generation_configuration));

    assert_eq!(model_sampler_configuration.temperature_thousandths, 0);
    assert_eq!(model_sampler_configuration.top_p_thousandths, 900);
    assert_eq!(model_sampler_configuration.model_top_k, 40);
}

#[test]
fn should_use_the_model_declared_repetition_penalty() {
    let model_generation_configuration =
        br#"{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.05}"#;

    let model_sampler_configuration =
        super::discover_sampler_config(Some(model_generation_configuration));

    assert_eq!(
        model_sampler_configuration.repetition_penalty_thousandths,
        1_050
    );
}

#[test]
fn should_fall_back_to_the_neutral_repetition_penalty_without_an_artifact_value() {
    let model_sampler_configuration = super::discover_sampler_config(None);

    assert_eq!(
        model_sampler_configuration.repetition_penalty_thousandths, 1_000,
        "an absent artifact penalty must stay neutral so seeded sampling is unchanged"
    );
}

#[test]
fn should_fall_back_to_the_neutral_repetition_penalty_for_out_of_range_artifact_values() {
    for invalid_repetition_penalty in ["0.9", "2.5", "-1"] {
        let model_generation_configuration = format!(
            r#"{{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "repetition_penalty": {invalid_repetition_penalty}}}"#
        );

        let model_sampler_configuration =
            super::discover_sampler_config(Some(model_generation_configuration.as_bytes()));

        assert_eq!(
            model_sampler_configuration.repetition_penalty_thousandths, 1_000,
            "artifact penalty {invalid_repetition_penalty} must not change the sampling distribution"
        );
    }
}

#[test]
fn should_default_qwen4_temperature_to_0_7_when_artifact_omits_it_or_ships_stock_1_0() {
    let stock_qwen4_config =
        br#"{"do_sample": true, "temperature": 1.0, "top_k": 20, "top_p": 0.95}"#;
    let from_stock = super::discover_qwen4_sampler_config(Some(stock_qwen4_config));
    let from_absent = super::discover_qwen4_sampler_config(None);

    assert_eq!(from_stock.temperature_thousandths, 700);
    assert_eq!(from_stock.top_p_thousandths, 950);
    assert_eq!(from_stock.model_top_k, 20);
    assert_eq!(from_absent.temperature_thousandths, 700);
}

#[test]
fn should_preserve_non_stock_qwen4_artifact_temperatures_including_zero_and_custom_values() {
    let greedy_config = br#"{"temperature": 0.0, "top_k": 20, "top_p": 0.95}"#;
    let custom_config = br#"{"temperature": 0.6, "top_k": 20, "top_p": 0.8}"#;
    let high_custom_config = br#"{"temperature": 1.2, "top_k": 20, "top_p": 0.95}"#;

    assert_eq!(
        super::discover_qwen4_sampler_config(Some(greedy_config)).temperature_thousandths,
        0
    );
    assert_eq!(
        super::discover_qwen4_sampler_config(Some(custom_config)).temperature_thousandths,
        600
    );
    assert_eq!(
        super::discover_qwen4_sampler_config(Some(high_custom_config)).temperature_thousandths,
        1_200
    );
    assert_eq!(
        super::discover_qwen4_sampler_config(Some(b"{malformed")).temperature_thousandths,
        700,
        "malformed generation_config.json must safely fall back to Qwen 4's 0.7 default"
    );
    assert_eq!(
        super::discover_qwen4_sampler_config(Some(br#"{"temperature": 1.0004}"#))
            .temperature_thousandths,
        700,
        "values rounding to 1,000 thousandths replace stock 1.0 with 0.7"
    );
    assert_eq!(
        super::discover_qwen4_sampler_config(Some(br#"{"temperature": 0.999}"#))
            .temperature_thousandths,
        999,
        "distinct sub-1.0 temperatures in thousandths are preserved"
    );
}
