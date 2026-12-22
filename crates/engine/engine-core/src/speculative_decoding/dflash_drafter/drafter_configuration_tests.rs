use serde_json::{Value, json};

use super::drafter_configuration::{
    CandidateSelectorShape, DFlashDrafterConfiguration, DFlashDrafterConfigurationError,
    DrafterGeneration, DrafterLayerAttention, HEAD_ONLY_CANDIDATE_COUNT, MultiLaneTapIndexing,
};

/// The published `z-lab/Qwen3.8-27B-DFlash2` configuration's fields that
/// shape the forward pass.
pub(super) fn qwen38_27b_drafter_document() -> Value {
    json!({
        "architectures": ["DFlash2DraftModel"],
        "dflash_config": {
            "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
            "mask_token_id": 248070, "selector_rank": 256, "selector_top_k": 16,
            "target_layer_ids": [5, 19, 33, 47, 61]
        },
        "head_dim": 128, "hidden_size": 5120, "intermediate_size": 17408,
        "is_causal": false,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                        "sliding_attention", "sliding_attention"],
        "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
        "num_target_layers": 64, "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "sliding_window": 2048, "vocab_size": 248320
    })
}

#[test]
fn should_read_the_published_27b_drafter_configuration() {
    let configuration =
        DFlashDrafterConfiguration::from_config_document(&qwen38_27b_drafter_document())
            .expect("the published configuration reads");
    assert_eq!(configuration.tap_width(), 25_600);
    assert_eq!(configuration.proposal_count(), 7);
    assert_eq!(configuration.generation, DrafterGeneration::DFlash2);
    let convolution = configuration.convolution.expect("DFlash2 has convolutions");
    assert_eq!(convolution.group_count(), 320);
    assert_eq!(
        configuration.candidate_selector,
        Some(CandidateSelectorShape {
            rank: 256,
            candidate_count: 16
        })
    );
    assert_eq!(configuration.target_tap_layer_ids, vec![5, 19, 33, 47, 61]);
    assert_eq!(
        configuration.layer_attention,
        vec![DrafterLayerAttention::SlidingWindow; 5]
    );
    for layer_index in 0..5 {
        assert!(!configuration.layer_block_is_causal(layer_index));
    }
    assert_eq!(configuration.rope_theta, 10_000_000.0);
}

/// The published `ornith-ai/Ornith-1.5-35B-A3B-DFlash` configuration's
/// fields that shape the forward pass: no convolutions, no selector, one
/// full-attention layer and no declared causality.
fn ornith_35b_dflash_drafter_document() -> Value {
    json!({
        "architectures": ["DFlashDraftModel"],
        "dflash_config": {
            "block_size": 16, "mask_token_id": 248077,
            "target_layer_ids": [1, 6, 11, 16, 22, 27, 32, 37]
        },
        "head_dim": 128, "hidden_size": 2048, "intermediate_size": 6144,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                        "sliding_attention", "sliding_attention", "full_attention"],
        "num_attention_heads": 32, "num_hidden_layers": 6, "num_key_value_heads": 8,
        "num_target_layers": 40, "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "sliding_window": 4096, "vocab_size": 248320
    })
}

#[test]
fn should_read_the_published_first_generation_dflash_drafter() {
    let configuration =
        DFlashDrafterConfiguration::from_config_document(&ornith_35b_dflash_drafter_document())
            .expect("the published configuration reads");
    assert_eq!(configuration.generation, DrafterGeneration::DFlash);
    assert_eq!(configuration.convolution, None);
    assert_eq!(configuration.candidate_selector, None);
    assert_eq!(
        configuration.lattice_candidate_count(),
        HEAD_ONLY_CANDIDATE_COUNT
    );
    assert_eq!(configuration.tap_width(), 16_384);
    assert_eq!(configuration.context_row_limit(), None);
}

#[test]
fn should_make_sliding_layers_causal_and_the_full_layer_two_way_when_causality_is_undeclared() {
    let configuration =
        DFlashDrafterConfiguration::from_config_document(&ornith_35b_dflash_drafter_document())
            .expect("the published configuration reads");
    for sliding_layer_index in 0..5 {
        assert!(configuration.layer_block_is_causal(sliding_layer_index));
    }
    assert!(!configuration.layer_block_is_causal(5));
}

#[test]
fn should_apply_a_declared_causality_to_every_layer() {
    let mut document = ornith_35b_dflash_drafter_document();
    document["is_causal"] = json!(true);
    let configuration = DFlashDrafterConfiguration::from_config_document(&document)
        .expect("the configuration reads");
    assert!(configuration.layer_block_is_causal(5));
}

#[test]
fn should_refuse_a_drafter_that_declares_neither_generation() {
    let mut document = qwen38_27b_drafter_document();
    document["architectures"] = json!(["Qwen3ForCausalLM"]);
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&document),
        Err(DFlashDrafterConfigurationError::Architecture)
    );
}

#[test]
fn should_name_a_missing_selector_field_on_a_dflash2_drafter() {
    let mut document = qwen38_27b_drafter_document();
    document["dflash_config"]
        .as_object_mut()
        .expect("an object")
        .remove("selector_top_k");
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&document),
        Err(DFlashDrafterConfigurationError::Field {
            field: "selector_top_k"
        })
    );
}

#[test]
fn should_refuse_logit_soft_capping_it_does_not_implement() {
    let mut document = qwen38_27b_drafter_document();
    document["dflash_config"]["final_logit_softcapping"] = json!(30.0);
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&document),
        Err(DFlashDrafterConfigurationError::Unsupported {
            field: "final_logit_softcapping"
        })
    );
}

#[test]
fn should_accept_identity_values_for_the_optional_scales() {
    let mut document = qwen38_27b_drafter_document();
    document["dflash_config"]["output_multiplier"] = json!(1.0);
    document["dflash_config"]["input_embedding_scale"] = json!(1.0);
    assert!(DFlashDrafterConfiguration::from_config_document(&document).is_ok());
}

#[test]
fn should_refuse_a_tap_layer_beyond_the_target() {
    let mut document = qwen38_27b_drafter_document();
    document["dflash_config"]["target_layer_ids"] = json!([5, 64]);
    assert!(matches!(
        DFlashDrafterConfiguration::from_config_document(&document),
        Err(DFlashDrafterConfigurationError::Inconsistent { .. })
    ));
}

#[test]
fn should_refuse_a_block_with_no_proposal_slot() {
    let mut document = qwen38_27b_drafter_document();
    document["dflash_config"]["block_size"] = json!(1);
    assert!(matches!(
        DFlashDrafterConfiguration::from_config_document(&document),
        Err(DFlashDrafterConfigurationError::Inconsistent { .. })
    ));
}

#[test]
fn should_name_a_missing_field() {
    let mut document = qwen38_27b_drafter_document();
    document
        .as_object_mut()
        .expect("an object")
        .remove("sliding_window");
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&document),
        Err(DFlashDrafterConfigurationError::Field {
            field: "sliding_window"
        })
    );
}

#[test]
fn should_refuse_an_unknown_layer_type() {
    let mut document = qwen38_27b_drafter_document();
    document["layer_types"][2] = json!("linear_attention");
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&document),
        Err(DFlashDrafterConfigurationError::Field {
            field: "layer_types"
        })
    );
}

#[test]
fn should_limit_context_rows_to_the_window_when_every_layer_slides() {
    let configuration =
        DFlashDrafterConfiguration::from_config_document(&qwen38_27b_drafter_document())
            .expect("the published configuration reads");
    assert_eq!(configuration.context_row_limit(), Some(2_047));
}

#[test]
fn should_keep_every_context_row_when_any_layer_attends_to_all_of_it() {
    let mut configuration =
        DFlashDrafterConfiguration::from_config_document(&qwen38_27b_drafter_document())
            .expect("the published configuration reads");
    configuration.layer_attention[2] = DrafterLayerAttention::Full;
    assert_eq!(configuration.context_row_limit(), None);
}

#[test]
fn should_read_a_drafter_naming_both_architectures_as_dflash2() {
    let mut document = qwen38_27b_drafter_document();
    document["architectures"] = json!(["DFlashDraftModel", "DFlash2DraftModel"]);
    let configuration = DFlashDrafterConfiguration::from_config_document(&document)
        .expect("the configuration reads");
    assert_eq!(configuration.generation, DrafterGeneration::DFlash2);
}

#[test]
fn should_ignore_second_generation_fields_on_a_dflash_drafter() {
    let mut document = ornith_35b_dflash_drafter_document();
    document["dflash_config"]["conv_group_size"] = json!(16);
    document["dflash_config"]["selector_top_k"] = json!(16);
    let configuration = DFlashDrafterConfiguration::from_config_document(&document)
        .expect("the configuration reads");
    assert_eq!(configuration.convolution, None);
    assert_eq!(configuration.candidate_selector, None);
}

#[test]
fn should_refuse_a_convolution_with_no_group_width_or_no_taps() {
    for (field, value) in [("conv_group_size", 0), ("conv_kernel_size", 0)] {
        let mut document = qwen38_27b_drafter_document();
        document["dflash_config"][field] = json!(value);
        assert!(
            matches!(
                DFlashDrafterConfiguration::from_config_document(&document),
                Err(DFlashDrafterConfigurationError::Inconsistent { .. })
            ),
            "{field} of {value} must be refused"
        );
    }
}

#[test]
fn should_accept_null_num_target_layers_for_specforge_exports() {
    let mut document = qwen38_27b_drafter_document();
    document["num_target_layers"] = Value::Null;
    document["dflash_config"]["num_target_layers"] = Value::Null;
    let configuration = DFlashDrafterConfiguration::from_config_document(&document)
        .expect("null num_target_layers should parse");
    assert_eq!(configuration.target_layer_count, None);
    assert_eq!(configuration.target_tap_layer_ids, vec![5, 19, 33, 47, 61]);
    let mut nested_count = qwen38_27b_drafter_document();
    nested_count["num_target_layers"] = Value::Null;
    nested_count["dflash_config"]["num_target_layers"] = json!(64);
    let nested_configuration = DFlashDrafterConfiguration::from_config_document(&nested_count)
        .expect("nested dflash_config.num_target_layers should supply target_layer_count");
    assert_eq!(nested_configuration.target_layer_count, Some(64));
}

#[test]
fn should_refuse_malformed_or_negative_num_target_layers_and_negative_tap_ids() {
    let mut non_integer = qwen38_27b_drafter_document();
    non_integer["num_target_layers"] = json!("forty");
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&non_integer),
        Err(DFlashDrafterConfigurationError::Field {
            field: "num_target_layers"
        })
    );

    let mut negative_count = qwen38_27b_drafter_document();
    negative_count["num_target_layers"] = json!(-1);
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&negative_count),
        Err(DFlashDrafterConfigurationError::Field {
            field: "num_target_layers"
        })
    );

    let mut negative_tap = qwen38_27b_drafter_document();
    negative_tap["num_target_layers"] = Value::Null;
    negative_tap["dflash_config"]["target_layer_ids"] = json!([-1, 19]);
    assert!(matches!(
        DFlashDrafterConfiguration::from_config_document(&negative_tap),
        Err(DFlashDrafterConfigurationError::Inconsistent { .. })
    ));
}

pub(crate) fn speculators_27b_dflash2_document() -> Value {
    json!({
        "architectures": ["DFlash2DraftModel"],
        "aux_hidden_state_layer_ids": [5, 19, 33, 47, 61],
        "block_size": 8,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "draft_vocab_size": 248320,
        "mask_token_id": 248077,
        "selector_rank": 256,
        "selector_top_k": 16,
        "sliding_window_non_causal": true,
        "speculators_config": {
            "algorithm": "dflash2",
            "verifier": { "architectures": ["Qwen3_5ForConditionalGeneration"] }
        },
        "target_hidden_size": null,
        "transformer_layer_config": {
            "head_dim": 256, "hidden_size": 5120, "intermediate_size": 17408,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                            "sliding_attention", "sliding_attention"],
            "num_attention_heads": 20, "num_hidden_layers": 5, "num_key_value_heads": 4,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_section": [44, 44, 40],
                "partial_rotary_factor": 1.0,
                "rope_theta": 10000000,
                "rope_type": "default"
            },
            "sliding_window": 2048, "vocab_size": 248320
        }
    })
}

#[test]
fn should_read_all_full_attention_dflash_drafter_with_null_sliding_window() {
    let mut document = ornith_35b_dflash_drafter_document();
    document["num_hidden_layers"] = json!(5);
    document["layer_types"] = json!([
        "full_attention",
        "full_attention",
        "full_attention",
        "full_attention",
        "full_attention"
    ]);
    document["sliding_window"] = Value::Null;
    let configuration = DFlashDrafterConfiguration::from_config_document(&document)
        .expect("all-full-attention drafter with null sliding_window reads");
    assert_eq!(configuration.sliding_window, None);
    assert_eq!(configuration.context_row_limit(), None);
    for layer_index in 0..5 {
        assert!(!configuration.layer_block_is_causal(layer_index));
    }
}

#[test]
fn should_read_speculators_dflash2_configurations_across_sliding_and_full_layouts() {
    let redhat_configuration =
        DFlashDrafterConfiguration::from_config_document(&speculators_27b_dflash2_document())
            .expect("RedHatAI speculators DFlash2 config reads");
    assert_eq!(redhat_configuration.generation, DrafterGeneration::DFlash2);
    assert_eq!(redhat_configuration.head_dimension, 256);
    assert_eq!(redhat_configuration.attention_head_count, 20);
    assert_eq!(redhat_configuration.key_value_head_count, 4);
    assert_eq!(redhat_configuration.sliding_window, Some(2048));
    assert_eq!(redhat_configuration.context_row_limit(), Some(2047));
    assert_eq!(redhat_configuration.target_layer_count, None);
    assert_eq!(
        redhat_configuration.target_tap_layer_ids,
        vec![5, 19, 33, 47, 61]
    );
    assert!(!redhat_configuration.layer_block_is_causal(0));

    let mut full_attention_speculator = speculators_27b_dflash2_document();
    full_attention_speculator["block_size"] = json!(16);
    full_attention_speculator["transformer_layer_config"]["layer_types"] = json!([
        "full_attention",
        "full_attention",
        "full_attention",
        "full_attention",
        "full_attention"
    ]);
    full_attention_speculator["transformer_layer_config"]["sliding_window"] = Value::Null;
    full_attention_speculator["transformer_layer_config"]["rope_parameters"] =
        json!({"rope_theta": 10000.0, "rope_type": "default"});
    let full_configuration =
        DFlashDrafterConfiguration::from_config_document(&full_attention_speculator)
            .expect("full-attention speculators DFlash2 config reads");
    assert_eq!(full_configuration.block_size, 16);
    assert_eq!(full_configuration.sliding_window, None);
    assert_eq!(full_configuration.context_row_limit(), None);
    assert_eq!(full_configuration.rope_theta, 10_000.0);

    let mut causal_sliding_speculator = speculators_27b_dflash2_document();
    causal_sliding_speculator["sliding_window_non_causal"] = json!(false);
    causal_sliding_speculator["transformer_layer_config"]["layer_types"][4] =
        json!("full_attention");
    let causal_configuration =
        DFlashDrafterConfiguration::from_config_document(&causal_sliding_speculator)
            .expect("mixed sliding/full speculators config reads");
    assert!(causal_configuration.layer_block_is_causal(0));
    assert!(!causal_configuration.layer_block_is_causal(4));

    let mut omitted_non_causal_speculator = speculators_27b_dflash2_document();
    omitted_non_causal_speculator
        .as_object_mut()
        .expect("an object")
        .remove("sliding_window_non_causal");
    omitted_non_causal_speculator["target_hidden_size"] = json!(5120);
    let omitted_configuration =
        DFlashDrafterConfiguration::from_config_document(&omitted_non_causal_speculator)
            .expect("omitted sliding_window_non_causal and matching target_hidden_size read");
    assert!(!omitted_configuration.layer_block_is_causal(0));
}

#[test]
fn should_read_speculators_first_generation_dflash_configuration() {
    let mut document = speculators_27b_dflash2_document();
    document["architectures"] = json!(["DFlashDraftModel"]);
    document["speculators_config"]["algorithm"] = json!("dflash");
    let object = document.as_object_mut().expect("an object");
    object.remove("sliding_window_non_causal");
    object.remove("conv_group_size");
    object.remove("conv_kernel_size");
    object.remove("selector_rank");
    object.remove("selector_top_k");
    let configuration = DFlashDrafterConfiguration::from_config_document(&document)
        .expect("speculators v1 DFlash config reads");
    assert_eq!(configuration.generation, DrafterGeneration::DFlash);
    assert_eq!(configuration.convolution, None);
    assert_eq!(configuration.candidate_selector, None);
    assert_eq!(configuration.head_dimension, 256);
    assert_eq!(configuration.target_tap_layer_ids, vec![5, 19, 33, 47, 61]);
    assert!(configuration.layer_block_is_causal(0));
}

#[test]
fn should_refuse_null_sliding_window_when_any_layer_slides() {
    let mut document = ornith_35b_dflash_drafter_document();
    document["sliding_window"] = Value::Null;
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&document),
        Err(DFlashDrafterConfigurationError::Field {
            field: "sliding_window"
        })
    );
}

#[test]
fn should_refuse_unsupported_speculators_algorithms_and_overrides() {
    let mut dspark = speculators_27b_dflash2_document();
    dspark["speculators_config"]["algorithm"] = json!("dspark");
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&dspark),
        Err(DFlashDrafterConfigurationError::Unsupported {
            field: "speculators_config.algorithm"
        })
    );

    let mut algorithm_mismatch = speculators_27b_dflash2_document();
    algorithm_mismatch["speculators_config"]["algorithm"] = json!("dflash");
    assert!(matches!(
        DFlashDrafterConfiguration::from_config_document(&algorithm_mismatch),
        Err(DFlashDrafterConfigurationError::Inconsistent { .. })
    ));

    let mut partial_rope = speculators_27b_dflash2_document();
    partial_rope["transformer_layer_config"]["rope_parameters"]["partial_rotary_factor"] =
        json!(0.5);
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&partial_rope),
        Err(DFlashDrafterConfigurationError::Unsupported {
            field: "rope_parameters.partial_rotary_factor"
        })
    );

    let mut reduced_vocab = speculators_27b_dflash2_document();
    reduced_vocab["draft_vocab_size"] = json!(32768);
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&reduced_vocab),
        Err(DFlashDrafterConfigurationError::Unsupported {
            field: "draft_vocab_size"
        })
    );

    let mut mismatched_target_hidden = speculators_27b_dflash2_document();
    mismatched_target_hidden["target_hidden_size"] = json!(4096);
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&mismatched_target_hidden),
        Err(DFlashDrafterConfigurationError::Unsupported {
            field: "target_hidden_size"
        })
    );
}

pub(crate) fn speculators_qwen4_35b_dflash2_document() -> Value {
    json!({
        "architectures": ["DFlash2DraftModel"],
        "aux_hidden_state_layer_ids": [0, 3, 28, 35, 39],
        "block_size": 8,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "draft_vocab_size": 248320,
        "mask_token_id": 248044,
        "selector_rank": 256,
        "selector_top_k": 16,
        "sliding_window_non_causal": true,
        "speculators_config": {
            "algorithm": "dflash2",
            "verifier": { "architectures": ["Qwen4MoeForConditionalGeneration"] }
        },
        "target_hidden_size": null,
        "transformer_layer_config": {
            "head_dim": 256, "hidden_size": 2048, "intermediate_size": 6144,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                            "sliding_attention", "sliding_attention"],
            "num_attention_heads": 16, "num_hidden_layers": 5, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 1.0,
                "rope_theta": 10000000,
                "rope_type": "default"
            },
            "sliding_window": 2048, "vocab_size": 248320
        }
    })
}

#[test]
fn should_shift_post_layer_zlab_taps_and_preserve_pre_layer_speculators_taps_on_multi_lane_targets()
{
    let zlab_configuration =
        DFlashDrafterConfiguration::from_config_document(&qwen38_27b_drafter_document())
            .expect("z-lab DFlash2 configuration reads");
    assert_eq!(
        zlab_configuration.multi_lane_tap_indexing,
        MultiLaneTapIndexing::PostLayer
    );
    assert_eq!(
        zlab_configuration.multi_lane_capture_layer_ids(),
        vec![6, 20, 34, 48, 62]
    );

    let redhat_qwen4_configuration =
        DFlashDrafterConfiguration::from_config_document(&speculators_qwen4_35b_dflash2_document())
            .expect("RedHatAI Qwen4-35B-A3B speculators DFlash2 configuration reads");
    assert_eq!(
        redhat_qwen4_configuration.multi_lane_tap_indexing,
        MultiLaneTapIndexing::PreLayer
    );
    assert_eq!(
        redhat_qwen4_configuration.multi_lane_capture_layer_ids(),
        vec![0, 3, 28, 35, 39]
    );
    assert_eq!(redhat_qwen4_configuration.head_dimension, 256);
    assert_eq!(redhat_qwen4_configuration.attention_head_count, 16);
    assert_eq!(redhat_qwen4_configuration.key_value_head_count, 2);
    assert_eq!(redhat_qwen4_configuration.mask_token_id, 248_044);
    assert!(!redhat_qwen4_configuration.layer_block_is_causal(0));
}

#[test]
fn should_enforce_pre_layer_final_mixer_boundary_and_reject_overflow_or_empty_speculators_taps() {
    let mut final_mixer_speculator = speculators_qwen4_35b_dflash2_document();
    final_mixer_speculator["num_target_layers"] = json!(40);
    final_mixer_speculator["aux_hidden_state_layer_ids"] = json!([0, 3, 28, 35, 40]);
    let final_mixer_configuration =
        DFlashDrafterConfiguration::from_config_document(&final_mixer_speculator)
            .expect("PreLayer tap at num_target_layers names the final mixer");
    assert_eq!(
        final_mixer_configuration.multi_lane_capture_layer_ids(),
        vec![0, 3, 28, 35, 40]
    );

    let mut beyond_final_mixer = final_mixer_speculator;
    beyond_final_mixer["aux_hidden_state_layer_ids"] = json!([0, 41]);
    assert!(matches!(
        DFlashDrafterConfiguration::from_config_document(&beyond_final_mixer),
        Err(DFlashDrafterConfigurationError::Inconsistent { .. })
    ));

    let mut overflowing_zlab = qwen38_27b_drafter_document();
    overflowing_zlab["num_target_layers"] = Value::Null;
    overflowing_zlab["dflash_config"]["target_layer_ids"] = json!([i32::MAX]);
    assert!(matches!(
        DFlashDrafterConfiguration::from_config_document(&overflowing_zlab),
        Err(DFlashDrafterConfigurationError::Inconsistent { .. })
    ));

    for invalid_aux_taps in [json!([]), json!([-1, 3])] {
        let mut invalid_speculator = speculators_qwen4_35b_dflash2_document();
        invalid_speculator["aux_hidden_state_layer_ids"] = invalid_aux_taps;
        assert!(matches!(
            DFlashDrafterConfiguration::from_config_document(&invalid_speculator),
            Err(DFlashDrafterConfigurationError::Inconsistent { .. })
        ));
    }
}
