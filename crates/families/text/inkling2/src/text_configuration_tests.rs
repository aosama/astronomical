use serde_json::json;

use super::text_configuration::{InklingConfigurationError, InklingTextConfiguration};

/// The language-model half of the published pack's `config.json`.
const PACK_CONFIG: &str = include_str!("fixtures/pack_config.json");

fn pack_config() -> serde_json::Value {
    serde_json::from_str(PACK_CONFIG).expect("the pack config fixture is JSON")
}

#[test]
fn should_read_the_pack_configuration() {
    let configuration =
        InklingTextConfiguration::from_config(&pack_config()).expect("the pack is served");
    assert_eq!(configuration.physical_layer_count, 24);
    assert_eq!(configuration.hidden_size, 2304);
    assert_eq!(configuration.scored_vocabulary_size, 200_058);
    assert_eq!(configuration.query_head_count, 24);
    assert_eq!(configuration.key_value_head_count, 8);
    assert_eq!(configuration.sliding_window_tokens, 1024);
    assert_eq!(configuration.convolution_kernel_tokens, 4);
    assert_eq!(configuration.experts_per_token, 8);
    assert_eq!(configuration.log_scaling_floor_tokens, 8192.0);
    assert_eq!(
        (configuration.affine_group_size, configuration.affine_bits),
        (64, 4)
    );
}

#[test]
fn should_slide_on_every_layer_but_the_last_of_each_six() {
    let configuration =
        InklingTextConfiguration::from_config(&pack_config()).expect("the pack is served");
    let full_attention_layers: Vec<usize> = (0..configuration.physical_layer_count)
        .filter(|physical_layer| !configuration.layer_slides(*physical_layer))
        .collect();
    assert_eq!(full_attention_layers, vec![5, 11, 17, 23]);
}

#[test]
fn should_open_a_residual_block_on_the_first_layer_and_every_sixth_after() {
    let configuration =
        InklingTextConfiguration::from_config(&pack_config()).expect("the pack is served");
    assert!(configuration.layer_opens_residual_block(0));
    assert!(!configuration.layer_opens_residual_block(5));
    assert!(configuration.layer_opens_residual_block(6));
    assert!(configuration.layer_opens_residual_block(18));
    assert!(!configuration.layer_opens_residual_block(23));
}

#[test]
fn should_name_the_field_a_config_is_missing() {
    let mut config = pack_config();
    config["text_config"]
        .as_object_mut()
        .expect("the text config is an object")
        .remove("sliding_window_size");
    assert_eq!(
        InklingTextConfiguration::from_config(&config),
        Err(InklingConfigurationError::Missing("sliding_window_size"))
    );
    assert_eq!(
        InklingTextConfiguration::from_config(&json!({})),
        Err(InklingConfigurationError::Missing("text_config"))
    );
}

#[test]
fn should_refuse_a_zero_width_and_unequal_head_shapes() {
    let mut zero_width = pack_config();
    zero_width["text_config"]["hidden_size"] = json!(0);
    assert_eq!(
        InklingTextConfiguration::from_config(&zero_width),
        Err(InklingConfigurationError::OutOfRange("hidden_size"))
    );
    let mut unequal_heads = pack_config();
    unequal_heads["text_config"]["swa_head_dim"] = json!(64);
    assert_eq!(
        InklingTextConfiguration::from_config(&unequal_heads),
        Err(InklingConfigurationError::UnequalHeadShapes)
    );
}
