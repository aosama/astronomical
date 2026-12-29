//! Unit tests for reading a Laya artifact's `config.json`.

use decision_contract::DecisionQuestionKind;
use decision_contract::calibration::MINIMUM_APPLIED_TEMPERATURE;

use super::{LayaConfiguration, LayaConfigurationError};
use crate::modernbert_trunk::configuration::ModernBertConfigurationError;

/// A config shaped like the published English checkpoint's.
fn english_checkpoint_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "laya",
        "encoder": {
            "hidden_size": 1024,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "max_position_embeddings": 8192,
            "local_attention": 128,
            "global_attn_every_n_layers": 3,
            "rope_parameters": {
                "full_attention": { "rope_theta": 160_000.0 },
                "sliding_attention": { "rope_theta": 10_000.0 },
            },
            "layer_norm_eps": 1e-5,
            "pad_token_id": 50_283,
            "cls_token_id": 50_281,
            "sep_token_id": 50_282,
        },
        "head_layers": 2,
        "max_len": 512,
        "head_max_len": 192,
        "temperature": [1.6, 1.25, 2.0],
        "temperature_by_options": { "choice:3-5": 1.75, "choice:11+": 0.1 },
        "quantization": { "group_size": 32, "bits": 8 },
    })
}

fn parse_error_of(config_document: &serde_json::Value) -> LayaConfigurationError {
    LayaConfiguration::from_config_value(config_document).expect_err("the config must be refused")
}

#[test]
fn should_parse_published_and_default_configurations_and_clamp_sharpening_temperatures() {
    let published = LayaConfiguration::from_config_value(&english_checkpoint_config())
        .expect("the published shape is supported");
    assert_eq!(published.encoder.hidden_size, 1024);
    assert_eq!(published.encoder.quantization_group_size, 32);
    assert_eq!(published.head_layer_count, 2);
    assert_eq!(published.sequence_limits.maximum_sequence_tokens, 512);
    assert_eq!(published.sequence_limits.head_token_budget, 192);
    assert_eq!(published.head_attention_head_count(), 16);
    let temperatures = &published.temperature_table;
    assert_eq!(
        temperatures.temperature_for(DecisionQuestionKind::Choice, 4),
        1.75
    );
    assert_eq!(
        temperatures.temperature_for(DecisionQuestionKind::Choice, 2),
        1.6
    );
    assert_eq!(
        temperatures.temperature_for(DecisionQuestionKind::Score, 3),
        1.25
    );
    assert_eq!(
        temperatures.temperature_for(DecisionQuestionKind::Noul, 2),
        2.0
    );
    assert_eq!(
        temperatures.temperature_for(DecisionQuestionKind::Choice, 12),
        MINIMUM_APPLIED_TEMPERATURE
    );

    let mut defaulted_document = english_checkpoint_config();
    let config_fields = defaulted_document.as_object_mut().expect("an object");
    for omitted_field in [
        "head_layers",
        "max_len",
        "head_max_len",
        "temperature",
        "temperature_by_options",
    ] {
        config_fields.remove(omitted_field);
    }
    let defaulted =
        LayaConfiguration::from_config_value(&defaulted_document).expect("defaults are supported");
    assert_eq!(defaulted.head_layer_count, 2);
    assert_eq!(defaulted.sequence_limits.maximum_sequence_tokens, 512);
    assert_eq!(defaulted.sequence_limits.head_token_budget, 192);
    assert_eq!(
        defaulted
            .temperature_table
            .temperature_for(DecisionQuestionKind::Noul, 2),
        1.0
    );

    let mut narrow_document = english_checkpoint_config();
    narrow_document["encoder"]["hidden_size"] = serde_json::json!(32);
    narrow_document["encoder"]["num_attention_heads"] = serde_json::json!(2);
    let narrow = LayaConfiguration::from_config_value(&narrow_document)
        .expect("a narrow encoder is supported");
    assert_eq!(narrow.head_attention_head_count(), 1);
}

#[test]
fn should_accept_head_depth_layout_and_sequence_limit_boundaries_and_refuse_out_of_range() {
    let mut sequential = english_checkpoint_config();
    sequential["option_layout"] = serde_json::json!("sequential");
    assert!(LayaConfiguration::from_config_value(&sequential).is_ok());

    let mut parallel = english_checkpoint_config();
    parallel["option_layout"] = serde_json::json!("parallel");
    assert!(matches!(
        parse_error_of(&parallel),
        LayaConfigurationError::UnsupportedOptionLayout { .. }
    ));

    for valid_head_layers in [0, 8] {
        let mut document = english_checkpoint_config();
        document["head_layers"] = serde_json::json!(valid_head_layers);
        let parsed = LayaConfiguration::from_config_value(&document).expect("supported depth");
        assert_eq!(parsed.head_layer_count, valid_head_layers);
    }
    let mut too_deep = english_checkpoint_config();
    too_deep["head_layers"] = serde_json::json!(9);
    assert_eq!(
        parse_error_of(&too_deep),
        LayaConfigurationError::TooManyHeadLayers {
            actual: 9,
            maximum: 8,
        }
    );

    for (max_tokens, head_budget) in [(8, 7), (8192, 192)] {
        let mut boundary_document = english_checkpoint_config();
        boundary_document["max_len"] = serde_json::json!(max_tokens);
        boundary_document["head_max_len"] = serde_json::json!(head_budget);
        assert!(LayaConfiguration::from_config_value(&boundary_document).is_ok());
    }
    for (max_tokens, head_budget) in [(7, 4), (512, 512), (512, 600), (512, 0), (8193, 192)] {
        let mut unusable_document = english_checkpoint_config();
        unusable_document["max_len"] = serde_json::json!(max_tokens);
        unusable_document["head_max_len"] = serde_json::json!(head_budget);
        assert!(matches!(
            parse_error_of(&unusable_document),
            LayaConfigurationError::UnusableSequenceLimits { .. }
        ));
    }
}

#[test]
fn should_refuse_missing_blocks_non_integer_limits_uneven_heads_and_malformed_temperatures() {
    let mut non_integer_limit = english_checkpoint_config();
    non_integer_limit["max_len"] = serde_json::json!("512");
    assert_eq!(
        parse_error_of(&non_integer_limit),
        LayaConfigurationError::InvalidField {
            field_name: "max_len",
        }
    );

    for malformed_temperatures in [
        serde_json::json!([1.0, 1.0]),
        serde_json::json!([1.0, "warm", 1.0]),
        serde_json::json!(1.5),
    ] {
        let mut document = english_checkpoint_config();
        document["temperature"] = malformed_temperatures;
        assert_eq!(
            parse_error_of(&document),
            LayaConfigurationError::MalformedTemperatures
        );
    }
    for malformed_buckets in [
        serde_json::json!([1.0]),
        serde_json::json!({ "choice:2": "warm" }),
    ] {
        let mut document = english_checkpoint_config();
        document["temperature_by_options"] = malformed_buckets;
        assert_eq!(
            parse_error_of(&document),
            LayaConfigurationError::MalformedBucketTemperatures
        );
    }

    let mut without_encoder = english_checkpoint_config();
    without_encoder
        .as_object_mut()
        .expect("an object")
        .remove("encoder");
    assert_eq!(
        parse_error_of(&without_encoder),
        LayaConfigurationError::MissingEncoder
    );

    let mut without_quantization = english_checkpoint_config();
    without_quantization
        .as_object_mut()
        .expect("an object")
        .remove("quantization");
    assert_eq!(
        parse_error_of(&without_quantization),
        LayaConfigurationError::Encoder(ModernBertConfigurationError::MissingQuantization)
    );

    let mut uneven_head_document = english_checkpoint_config();
    uneven_head_document["encoder"]["hidden_size"] = serde_json::json!(200);
    uneven_head_document["encoder"]["num_attention_heads"] = serde_json::json!(8);
    uneven_head_document["quantization"] = serde_json::json!({ "group_size": 8, "bits": 8 });
    assert_eq!(
        parse_error_of(&uneven_head_document),
        LayaConfigurationError::UnevenHeadAttentionWidth {
            hidden_size: 200,
            head_count: 3,
        }
    );
}
