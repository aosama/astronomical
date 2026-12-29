//! Beside-source tests for the decomposed `Qwen3_5TextConfig` validation units.
//!
//! Text configs are built from JSON fixtures in the house style: one compact
//! valid baseline per feed-forward family, with per-test field overrides. The
//! precedence assertions pin the original single-pass check order.

use serde_json::{Value, json};

use super::{
    Qwen3_5ConfigError, Qwen3_5FeedForwardArchitecture, Qwen3_5TextConfig,
    validate_attention_and_expert_head_counts, validate_boolean_flags_and_mamba_dtype,
    validate_exact_text_values, validate_layer_types, validate_linear_attention_shape_bounds,
    validate_numeric_fields_are_positive,
};

const BASELINE_DENSE_TEXT_CONFIG_JSON: &str = r#"
{
    "attention_bias": false,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "intermediate_size": 512,
    "layer_types": ["linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 32,
    "linear_num_key_heads": 8,
    "linear_num_value_heads": 16,
    "linear_value_head_dim": 32,
    "max_position_embeddings": 4096,
    "mlp_bias": false,
    "model_type": "qwen3_5_text",
    "norm_topk_prob": true,
    "num_attention_heads": 16,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 0.000001,
    "vocab_size": 1000
}
"#;

const BASELINE_MOE_TEXT_CONFIG_JSON: &str = r#"
{
    "attention_bias": false,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "layer_types": ["linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 32,
    "linear_num_key_heads": 8,
    "linear_num_value_heads": 16,
    "linear_value_head_dim": 32,
    "max_position_embeddings": 4096,
    "mlp_bias": false,
    "model_type": "qwen3_5_moe_text",
    "moe_intermediate_size": 512,
    "norm_topk_prob": true,
    "num_attention_heads": 16,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 0.000001,
    "shared_expert_intermediate_size": 512,
    "vocab_size": 1000
}
"#;

const MAXIMUM_MLX_SHAPE_DIMENSION: u64 = i32::MAX as u64;

fn baseline_dense_text_config_value() -> Value {
    serde_json::from_str(BASELINE_DENSE_TEXT_CONFIG_JSON)
        .expect("the dense baseline text config should decode as JSON")
}

fn baseline_moe_text_config_value() -> Value {
    serde_json::from_str(BASELINE_MOE_TEXT_CONFIG_JSON)
        .expect("the MoE baseline text config should decode as JSON")
}

fn text_config_from_value(text_config_document: Value) -> Qwen3_5TextConfig {
    serde_json::from_value(text_config_document).expect("the text config should deserialize")
}

fn dense_text_config_with(field_overrides: &[(&str, Value)]) -> Qwen3_5TextConfig {
    let mut text_config_document = baseline_dense_text_config_value();
    for (field_name, field_override) in field_overrides {
        text_config_document[field_name] = field_override.clone();
    }
    text_config_from_value(text_config_document)
}

fn moe_text_config_with(field_overrides: &[(&str, Value)]) -> Qwen3_5TextConfig {
    let mut text_config_document = baseline_moe_text_config_value();
    for (field_name, field_override) in field_overrides {
        text_config_document[field_name] = field_override.clone();
    }
    text_config_from_value(text_config_document)
}

#[test]
fn should_validate_exact_text_values_boolean_flags_and_mamba_dtypes_with_error_precedence() {
    assert!(validate_exact_text_values(&dense_text_config_with(&[]), "qwen3_5_text").is_ok());
    assert!(validate_exact_text_values(&moe_text_config_with(&[]), "qwen3_5_moe_text").is_ok());

    for (overrides, expected_field) in [
        (
            &[("model_type", json!("qwen3_text"))][..],
            "text_config.model_type",
        ),
        (
            &[("hidden_act", json!("gelu"))][..],
            "text_config.hidden_act",
        ),
        (
            &[
                ("model_type", json!("qwen3_text")),
                ("hidden_act", json!("gelu")),
            ][..],
            "text_config.model_type",
        ),
    ] {
        assert!(matches!(
            validate_exact_text_values(&dense_text_config_with(overrides), "qwen3_5_text"),
            Err(Qwen3_5ConfigError::UnexpectedStringValue { field_name, .. })
                if field_name == expected_field
        ));
    }

    assert!(validate_boolean_flags_and_mamba_dtype(&dense_text_config_with(&[])).is_ok());
    for allowed_mamba_dtype in ["bfloat16", "float32"] {
        let mamba_config =
            dense_text_config_with(&[("mamba_ssm_dtype", json!(allowed_mamba_dtype))]);
        assert!(validate_boolean_flags_and_mamba_dtype(&mamba_config).is_ok());
    }

    for (overrides, expected_field) in [
        (
            &[("attention_bias", json!(true))][..],
            "text_config.attention_bias",
        ),
        (&[("mlp_bias", json!(true))][..], "text_config.mlp_bias"),
        (
            &[("norm_topk_prob", json!(false))][..],
            "text_config.norm_topk_prob",
        ),
        (
            &[
                ("attention_bias", json!(true)),
                ("mamba_ssm_dtype", json!("float16")),
            ][..],
            "text_config.attention_bias",
        ),
    ] {
        assert!(matches!(
            validate_boolean_flags_and_mamba_dtype(&dense_text_config_with(overrides)),
            Err(Qwen3_5ConfigError::UnexpectedBooleanValue { field_name, .. })
                if field_name == expected_field
        ));
    }
    let float16_mamba = dense_text_config_with(&[("mamba_ssm_dtype", json!("float16"))]);
    assert!(matches!(
        validate_boolean_flags_and_mamba_dtype(&float16_mamba),
        Err(Qwen3_5ConfigError::InvalidConfigValueDynamic { description })
            if description.contains("text_config.mamba_ssm_dtype")
    ));
}

const REQUIRED_POSITIVE_DENSE_FIELDS: [&str; 13] = [
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "max_position_embeddings",
    "linear_conv_kernel_dim",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "intermediate_size",
];

const REQUIRED_POSITIVE_MOE_FIELDS: [&str; 4] = [
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
];

#[test]
fn should_validate_positive_numeric_dimensions_for_dense_and_moe_architectures() {
    assert!(
        validate_numeric_fields_are_positive(
            &dense_text_config_with(&[]),
            Qwen3_5FeedForwardArchitecture::Dense,
        )
        .is_ok()
    );
    assert!(
        validate_numeric_fields_are_positive(
            &dense_text_config_with(&[("intermediate_size", json!(1))]),
            Qwen3_5FeedForwardArchitecture::Dense,
        )
        .is_ok()
    );
    assert!(
        validate_numeric_fields_are_positive(
            &moe_text_config_with(&[("intermediate_size", json!(0))]),
            Qwen3_5FeedForwardArchitecture::MixtureOfExperts,
        )
        .is_ok()
    );

    for dense_field_name in REQUIRED_POSITIVE_DENSE_FIELDS {
        let zeroed_dense = dense_text_config_with(&[(dense_field_name, json!(0))]);
        assert!(
            validate_numeric_fields_are_positive(
                &zeroed_dense,
                Qwen3_5FeedForwardArchitecture::Dense,
            )
            .is_err(),
            "zeroed '{dense_field_name}' must fail dense positivity"
        );
    }

    for moe_field_name in REQUIRED_POSITIVE_MOE_FIELDS {
        let zeroed_moe = moe_text_config_with(&[(moe_field_name, json!(0))]);
        assert!(
            validate_numeric_fields_are_positive(
                &zeroed_moe,
                Qwen3_5FeedForwardArchitecture::MixtureOfExperts,
            )
            .is_err(),
            "zeroed '{moe_field_name}' must fail MoE positivity"
        );
    }
}

#[test]
fn should_validate_attention_head_divisibility_and_expert_dimensions_with_error_precedence() {
    assert!(
        validate_attention_and_expert_head_counts(
            &dense_text_config_with(&[]),
            Qwen3_5FeedForwardArchitecture::Dense,
        )
        .is_ok()
    );
    assert!(
        validate_attention_and_expert_head_counts(
            &moe_text_config_with(&[("num_experts_per_tok", json!(256))]),
            Qwen3_5FeedForwardArchitecture::MixtureOfExperts,
        )
        .is_ok()
    );

    for (invalid_moe, expected_substring) in [
        (
            moe_text_config_with(&[("num_attention_heads", json!(15))]),
            "divide evenly",
        ),
        (
            moe_text_config_with(&[("num_experts_per_tok", json!(257))]),
            "must not exceed num_experts",
        ),
        (
            moe_text_config_with(&[
                ("num_attention_heads", json!(15)),
                ("num_experts_per_tok", json!(257)),
            ]),
            "divide evenly",
        ),
    ] {
        assert!(matches!(
            validate_attention_and_expert_head_counts(
                &invalid_moe,
                Qwen3_5FeedForwardArchitecture::MixtureOfExperts,
            ),
            Err(Qwen3_5ConfigError::InvalidConfigValue { description })
                if description.contains(expected_substring)
        ));
    }

    for (sparse_field_name, sparse_value) in [
        ("num_experts", 4),
        ("num_experts_per_tok", 2),
        ("moe_intermediate_size", 8),
        ("shared_expert_intermediate_size", 8),
    ] {
        let dense_with_sparse = dense_text_config_with(&[(sparse_field_name, json!(sparse_value))]);
        assert!(matches!(
            validate_attention_and_expert_head_counts(
                &dense_with_sparse,
                Qwen3_5FeedForwardArchitecture::Dense,
            ),
            Err(Qwen3_5ConfigError::InvalidConfigValue { description })
                if description.contains("must not declare sparse-expert dimensions")
        ));
    }
}

#[test]
fn should_enforce_mlx_signed_32_bit_shape_bounds_on_linear_attention_dimensions() {
    assert!(validate_linear_attention_shape_bounds(&dense_text_config_with(&[])).is_ok());

    let at_boundary = dense_text_config_with(&[
        ("linear_num_value_heads", json!(1)),
        ("linear_value_head_dim", json!(MAXIMUM_MLX_SHAPE_DIMENSION)),
        ("linear_key_head_dim", json!(0)),
    ]);
    assert!(validate_linear_attention_shape_bounds(&at_boundary).is_ok());

    let just_beyond_boundary = dense_text_config_with(&[
        ("linear_num_value_heads", json!(1)),
        ("linear_value_head_dim", json!(MAXIMUM_MLX_SHAPE_DIMENSION)),
        ("linear_key_head_dim", json!(1)),
    ]);
    assert!(validate_linear_attention_shape_bounds(&just_beyond_boundary).is_err());

    for oversized_field_name in [
        "linear_conv_kernel_dim",
        "linear_num_value_heads",
        "linear_value_head_dim",
        "linear_key_head_dim",
    ] {
        let oversized = dense_text_config_with(&[(
            oversized_field_name,
            json!(MAXIMUM_MLX_SHAPE_DIMENSION + 1),
        )]);
        assert!(matches!(
            validate_linear_attention_shape_bounds(&oversized),
            Err(Qwen3_5ConfigError::InvalidConfigValue { description })
                if description.contains("MLX signed 32-bit shape range")
        ));
    }

    let overflowing_state_width = dense_text_config_with(&[
        ("linear_num_key_heads", json!(1_073_741_824_u64)),
        ("linear_key_head_dim", json!(4)),
    ]);
    assert!(matches!(
        validate_linear_attention_shape_bounds(&overflowing_state_width),
        Err(Qwen3_5ConfigError::InvalidConfigValue { description })
            if description.contains("MLX signed 32-bit shape range")
    ));
}

#[test]
fn should_validate_layer_types_with_count_precedence_and_full_text_config_architectures() {
    assert!(validate_layer_types(&dense_text_config_with(&[])).is_ok());
    let empty_decoder =
        dense_text_config_with(&[("layer_types", json!([])), ("num_hidden_layers", json!(0))]);
    assert!(validate_layer_types(&empty_decoder).is_ok());

    for mismatched_layers in [json!(["linear_attention"]), json!(["sliding_attention"])] {
        let count_mismatch = dense_text_config_with(&[("layer_types", mismatched_layers)]);
        assert!(matches!(
            validate_layer_types(&count_mismatch),
            Err(Qwen3_5ConfigError::LayerTypeCountMismatch {
                actual_layer_type_count: 1,
                expected_layer_type_count: 2,
            })
        ));
    }

    let unsupported_type = dense_text_config_with(&[(
        "layer_types",
        json!(["sliding_attention", "full_attention"]),
    )]);
    assert!(matches!(
        validate_layer_types(&unsupported_type),
        Err(Qwen3_5ConfigError::InvalidConfigValueDynamic { description })
            if description.contains("sliding_attention")
    ));

    let dense_config = dense_text_config_with(&[]);
    let moe_with_rope = moe_text_config_with(&[(
        "rope_parameters",
        json!({
            "mrope_interleaved": true,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000.0,
            "type": "default"
        }),
    )]);
    assert!(
        dense_config
            .validate(Qwen3_5FeedForwardArchitecture::Dense, None)
            .is_ok()
    );
    assert!(
        moe_text_config_with(&[])
            .validate(Qwen3_5FeedForwardArchitecture::MixtureOfExperts, None)
            .is_ok()
    );
    assert!(
        moe_with_rope
            .validate(Qwen3_5FeedForwardArchitecture::MixtureOfExperts, None)
            .is_ok()
    );
    assert!(matches!(
        dense_config.validate(Qwen3_5FeedForwardArchitecture::MixtureOfExperts, None),
        Err(Qwen3_5ConfigError::UnexpectedStringValue {
            field_name: "text_config.model_type",
            ..
        })
    ));
}
