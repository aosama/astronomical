use serde_json::{Value, json};

use super::drafter_configuration::{
    CandidateSelectorShape, DFlashDrafterConfiguration, DFlashDrafterConfigurationError,
    DrafterGeneration, DrafterLayerAttention, HEAD_ONLY_CANDIDATE_COUNT, MultiLaneTapIndexing,
    SelectorSoftcapMode,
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
fn should_read_published_dflash2_configuration_scales_and_context_limits() {
    let mut configuration =
        DFlashDrafterConfiguration::from_config_document(&qwen38_27b_drafter_document())
            .expect("the published configuration reads");
    assert_eq!(configuration.tap_width(), 25_600);
    assert_eq!(configuration.proposal_count(), 7);
    assert_eq!(configuration.generation, DrafterGeneration::DFlash2);
    assert_eq!(
        configuration
            .convolution
            .expect("DFlash2 has convolutions")
            .group_count(),
        320
    );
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
    assert_eq!(configuration.rope_theta, 10_000_000.0);
    assert_eq!(configuration.context_row_limit(), Some(2_047));
    for layer_index in 0..5 {
        assert!(!configuration.layer_block_is_causal(layer_index));
    }

    configuration.layer_attention[2] = DrafterLayerAttention::Full;
    assert_eq!(configuration.context_row_limit(), None);

    let mut dual_arch_with_scales = qwen38_27b_drafter_document();
    dual_arch_with_scales["architectures"] = json!(["DFlashDraftModel", "DFlash2DraftModel"]);
    dual_arch_with_scales["dflash_config"]["output_multiplier"] = json!(1.0);
    dual_arch_with_scales["dflash_config"]["input_embedding_scale"] = json!(1.0);
    let dual_configuration =
        DFlashDrafterConfiguration::from_config_document(&dual_arch_with_scales)
            .expect("dual architecture with identity scales reads");
    assert_eq!(dual_configuration.generation, DrafterGeneration::DFlash2);
}

#[test]
fn should_read_first_generation_dflash_causality_sliding_window_and_ignored_v2_fields() {
    let mut ornith_document = ornith_35b_dflash_drafter_document();
    ornith_document["dflash_config"]["conv_group_size"] = json!(16);
    ornith_document["dflash_config"]["selector_top_k"] = json!(16);
    let configuration = DFlashDrafterConfiguration::from_config_document(&ornith_document)
        .expect("the published v1 configuration reads and ignores v2 fields");
    assert_eq!(configuration.generation, DrafterGeneration::DFlash);
    assert_eq!(configuration.convolution, None);
    assert_eq!(configuration.candidate_selector, None);
    assert_eq!(
        configuration.lattice_candidate_count(),
        HEAD_ONLY_CANDIDATE_COUNT
    );
    assert_eq!(configuration.tap_width(), 16_384);
    assert_eq!(configuration.context_row_limit(), None);
    for sliding_layer_index in 0..5 {
        assert!(configuration.layer_block_is_causal(sliding_layer_index));
    }
    assert!(!configuration.layer_block_is_causal(5));

    ornith_document["is_causal"] = json!(true);
    let causal_configuration = DFlashDrafterConfiguration::from_config_document(&ornith_document)
        .expect("declared causality applies to every layer");
    assert!(causal_configuration.layer_block_is_causal(5));

    let mut all_full_document = ornith_35b_dflash_drafter_document();
    all_full_document["num_hidden_layers"] = json!(5);
    all_full_document["layer_types"] = json!([
        "full_attention",
        "full_attention",
        "full_attention",
        "full_attention",
        "full_attention"
    ]);
    all_full_document["sliding_window"] = Value::Null;
    let all_full_configuration =
        DFlashDrafterConfiguration::from_config_document(&all_full_document)
            .expect("all-full-attention drafter with null sliding_window reads");
    assert_eq!(all_full_configuration.sliding_window, None);
    assert_eq!(all_full_configuration.context_row_limit(), None);
    assert!(!all_full_configuration.layer_block_is_causal(0));
}

#[test]
fn should_read_speculators_dflash2_and_dflash_configurations_across_attention_layouts() {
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
    assert!(!redhat_configuration.layer_block_is_causal(0));

    let mut full_speculator = speculators_27b_dflash2_document();
    full_speculator["block_size"] = json!(16);
    full_speculator["transformer_layer_config"]["layer_types"] = json!([
        "full_attention",
        "full_attention",
        "full_attention",
        "full_attention",
        "full_attention"
    ]);
    full_speculator["transformer_layer_config"]["sliding_window"] = Value::Null;
    full_speculator["transformer_layer_config"]["rope_parameters"] =
        json!({"rope_theta": 10000.0, "rope_type": "default"});
    let full_configuration = DFlashDrafterConfiguration::from_config_document(&full_speculator)
        .expect("full-attention speculators DFlash2 config reads");
    assert_eq!(full_configuration.block_size, 16);
    assert_eq!(full_configuration.sliding_window, None);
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

    let mut v1_speculator = speculators_27b_dflash2_document();
    v1_speculator["architectures"] = json!(["DFlashDraftModel"]);
    v1_speculator["speculators_config"]["algorithm"] = json!("dflash");
    v1_speculator["target_hidden_size"] = json!(5120);
    for v2_field in [
        "sliding_window_non_causal",
        "conv_group_size",
        "conv_kernel_size",
        "selector_rank",
        "selector_top_k",
    ] {
        v1_speculator
            .as_object_mut()
            .expect("object")
            .remove(v2_field);
    }
    let v1_configuration = DFlashDrafterConfiguration::from_config_document(&v1_speculator)
        .expect("speculators v1 DFlash config reads");
    assert_eq!(v1_configuration.generation, DrafterGeneration::DFlash);
    assert_eq!(v1_configuration.convolution, None);
    assert!(v1_configuration.layer_block_is_causal(0));
}

#[test]
fn should_resolve_post_layer_zlab_and_pre_layer_speculators_multi_lane_taps_and_null_target_counts()
{
    let mut specforge_zlab = qwen38_27b_drafter_document();
    specforge_zlab["num_target_layers"] = Value::Null;
    specforge_zlab["dflash_config"]["num_target_layers"] = Value::Null;
    let zlab_configuration = DFlashDrafterConfiguration::from_config_document(&specforge_zlab)
        .expect("null num_target_layers parses");
    assert_eq!(zlab_configuration.target_layer_count, None);
    assert_eq!(
        zlab_configuration.multi_lane_tap_indexing,
        MultiLaneTapIndexing::PostLayer
    );
    assert_eq!(
        zlab_configuration.multi_lane_capture_layer_ids(),
        vec![6, 20, 34, 48, 62]
    );

    specforge_zlab["dflash_config"]["num_target_layers"] = json!(64);
    let nested_configuration = DFlashDrafterConfiguration::from_config_document(&specforge_zlab)
        .expect("nested num_target_layers parses");
    assert_eq!(nested_configuration.target_layer_count, Some(64));

    let mut qwen4_speculator = speculators_qwen4_35b_dflash2_document();
    let redhat_qwen4 = DFlashDrafterConfiguration::from_config_document(&qwen4_speculator)
        .expect("RedHatAI Qwen4 speculators config reads");
    assert_eq!(
        redhat_qwen4.multi_lane_tap_indexing,
        MultiLaneTapIndexing::PreLayer
    );
    assert_eq!(
        redhat_qwen4.multi_lane_capture_layer_ids(),
        vec![0, 3, 28, 35, 39]
    );
    assert_eq!(redhat_qwen4.mask_token_id, 248_044);

    qwen4_speculator["num_target_layers"] = json!(40);
    qwen4_speculator["aux_hidden_state_layer_ids"] = json!([0, 3, 28, 35, 40]);
    let final_mixer_configuration =
        DFlashDrafterConfiguration::from_config_document(&qwen4_speculator)
            .expect("PreLayer tap at num_target_layers names final mixer");
    assert_eq!(
        final_mixer_configuration.multi_lane_capture_layer_ids(),
        vec![0, 3, 28, 35, 40]
    );
}

#[test]
fn should_reject_missing_malformed_or_unknown_drafter_fields_and_architectures() {
    let mut wrong_arch = qwen38_27b_drafter_document();
    wrong_arch["architectures"] = json!(["Qwen3ForCausalLM"]);
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&wrong_arch),
        Err(DFlashDrafterConfigurationError::Architecture)
    );

    let mut missing_selector = qwen38_27b_drafter_document();
    missing_selector["dflash_config"]
        .as_object_mut()
        .expect("object")
        .remove("selector_top_k");
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&missing_selector),
        Err(DFlashDrafterConfigurationError::Field {
            field: "selector_top_k"
        })
    );

    let mut null_sliding_on_sliding_layers = ornith_35b_dflash_drafter_document();
    null_sliding_on_sliding_layers["sliding_window"] = Value::Null;
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&null_sliding_on_sliding_layers),
        Err(DFlashDrafterConfigurationError::Field {
            field: "sliding_window"
        })
    );

    let mut unknown_layer = qwen38_27b_drafter_document();
    unknown_layer["layer_types"][2] = json!("linear_attention");
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&unknown_layer),
        Err(DFlashDrafterConfigurationError::Field {
            field: "layer_types"
        })
    );

    for malformed_target_layers in [json!("forty"), json!(-1)] {
        let mut bad_count = qwen38_27b_drafter_document();
        bad_count["num_target_layers"] = malformed_target_layers;
        assert_eq!(
            DFlashDrafterConfiguration::from_config_document(&bad_count),
            Err(DFlashDrafterConfigurationError::Field {
                field: "num_target_layers"
            })
        );
    }
}

#[test]
fn should_parse_logit_softcapping_modes_and_reject_unsupported_overrides() {
    let mut softcapped = qwen38_27b_drafter_document();
    softcapped["dflash_config"]["final_logit_softcapping"] = json!(30.0);
    let before_correction = DFlashDrafterConfiguration::from_config_document(&softcapped)
        .expect("default before_correction softcap parses");
    assert_eq!(before_correction.final_logit_softcapping, Some(30.0));
    assert_eq!(
        before_correction.selector_softcap_mode,
        SelectorSoftcapMode::BeforeCorrection
    );
    assert_eq!(before_correction.pre_edge_logit_softcap(), Some(30.0));
    assert_eq!(before_correction.post_edge_logit_softcap(), None);

    softcapped["dflash_config"]["selector_softcap_mode"] = json!("after_correction");
    softcapped["num_target_layers"] = json!(48);
    softcapped["dflash_config"]["target_layer_ids"] = json!([5, 23, 41, 48]);
    let after_correction = DFlashDrafterConfiguration::from_config_document(&softcapped)
        .expect("Inkling-2 after_correction softcap and final-norm tap parse");
    assert_eq!(
        after_correction.selector_softcap_mode,
        SelectorSoftcapMode::AfterCorrection
    );
    assert_eq!(after_correction.pre_edge_logit_softcap(), None);
    assert_eq!(after_correction.post_edge_logit_softcap(), Some(30.0));

    let mut invalid_softcap = qwen38_27b_drafter_document();
    invalid_softcap["dflash_config"]["final_logit_softcapping"] = json!(-5.0);
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&invalid_softcap),
        Err(DFlashDrafterConfigurationError::Field {
            field: "final_logit_softcapping"
        })
    );

    let mut unknown_softcap_mode = qwen38_27b_drafter_document();
    unknown_softcap_mode["dflash_config"]["selector_softcap_mode"] = json!("during_attention");
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&unknown_softcap_mode),
        Err(DFlashDrafterConfigurationError::Unsupported {
            field: "selector_softcap_mode"
        })
    );

    let mut dspark = speculators_27b_dflash2_document();
    dspark["speculators_config"]["algorithm"] = json!("dspark");
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&dspark),
        Err(DFlashDrafterConfigurationError::Unsupported {
            field: "speculators_config.algorithm"
        })
    );

    let mut partial_rope = speculators_27b_dflash2_document();
    partial_rope["transformer_layer_config"]["rope_parameters"]["partial_rotary_factor"] =
        json!(0.5);
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&partial_rope),
        Err(DFlashDrafterConfigurationError::Unsupported {
            field: "rope_parameters.partial_rotary_factor"
        })
    );

    for (top_field, unsupported_setting) in [
        ("draft_vocab_size", json!(32768)),
        ("target_hidden_size", json!(4096)),
    ] {
        let mut unsupported_speculator = speculators_27b_dflash2_document();
        unsupported_speculator[top_field] = unsupported_setting;
        assert_eq!(
            DFlashDrafterConfiguration::from_config_document(&unsupported_speculator),
            Err(DFlashDrafterConfigurationError::Unsupported { field: top_field })
        );
    }
}

#[test]
fn should_reject_inconsistent_block_sizes_convolutions_algorithms_and_out_of_range_taps() {
    for (dflash_field, invalid_setting) in [
        ("block_size", json!(1)),
        ("conv_group_size", json!(0)),
        ("conv_kernel_size", json!(0)),
        ("target_layer_ids", json!([5, 65])),
    ] {
        let mut inconsistent_zlab = qwen38_27b_drafter_document();
        inconsistent_zlab["dflash_config"][dflash_field] = invalid_setting;
        assert!(matches!(
            DFlashDrafterConfiguration::from_config_document(&inconsistent_zlab),
            Err(DFlashDrafterConfigurationError::Inconsistent { .. })
        ));
    }

    for invalid_tap_list in [json!([-1, 19]), json!([i32::MAX])] {
        let mut bad_taps = qwen38_27b_drafter_document();
        bad_taps["num_target_layers"] = Value::Null;
        bad_taps["dflash_config"]["target_layer_ids"] = invalid_tap_list;
        assert!(matches!(
            DFlashDrafterConfiguration::from_config_document(&bad_taps),
            Err(DFlashDrafterConfigurationError::Inconsistent { .. })
        ));
    }

    let mut algorithm_mismatch = speculators_27b_dflash2_document();
    algorithm_mismatch["speculators_config"]["algorithm"] = json!("dflash");
    assert!(matches!(
        DFlashDrafterConfiguration::from_config_document(&algorithm_mismatch),
        Err(DFlashDrafterConfigurationError::Inconsistent { .. })
    ));

    for invalid_aux_taps in [json!([]), json!([-1, 3]), json!([0, 41])] {
        let mut invalid_speculator = speculators_qwen4_35b_dflash2_document();
        invalid_speculator["num_target_layers"] = json!(40);
        invalid_speculator["aux_hidden_state_layer_ids"] = invalid_aux_taps;
        assert!(matches!(
            DFlashDrafterConfiguration::from_config_document(&invalid_speculator),
            Err(DFlashDrafterConfigurationError::Inconsistent { .. })
        ));
    }
}

#[test]
fn should_parse_semi_ar_block_causal_temet_configuration_and_bypass_slot0_flag() {
    let temet_doc = json!({
        "architecture": "SemiARBlockCausalDFlash2",
        "architectures": ["SemiARBlockCausalDFlash2"],
        "hidden_size": 2304,
        "intermediate_size": 6912,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "sliding_window": 2048,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "vocab_size": 201024,
        "final_logit_softcapping": 30.0,
        "dflash_config": {
            "target_layer_ids": [5, 23, 41, 48],
            "block_size": 8,
            "mask_token_id": 200056,
            "selector_rank": 256,
            "selector_top_k": 16,
            "conv_kernel_size": 2,
            "conv_group_size": 16
        },
        "temet_v8_config": {
            "bypass_slot0_selector": true
        }
    });
    let configuration = DFlashDrafterConfiguration::from_config_document(&temet_doc)
        .expect("Temet SemiARBlockCausalDFlash2 config parses");
    assert_eq!(configuration.generation, DrafterGeneration::DFlash2);
    assert!(configuration.is_semi_ar_block_causal);
    assert!(configuration.bypass_slot0_selector);
    assert_eq!(
        configuration.layer_attention,
        vec![DrafterLayerAttention::SlidingWindow; 5]
    );
    assert!(!configuration.layer_block_is_causal(0));
    assert_eq!(
        configuration.selector_softcap_mode,
        SelectorSoftcapMode::AfterCorrection
    );
    assert_eq!(configuration.pre_edge_logit_softcap(), None);
    assert_eq!(configuration.post_edge_logit_softcap(), Some(30.0));
    assert_eq!(configuration.target_layer_count, None);

    // Boundary: explicit before_correction overrides the Semi-AR default,
    // and missing temet_v8_config leaves bypass_slot0_selector false.
    let mut explicit_before = temet_doc.clone();
    explicit_before["dflash_config"]["selector_softcap_mode"] = json!("before_correction");
    explicit_before
        .as_object_mut()
        .unwrap()
        .remove("temet_v8_config");
    let before = DFlashDrafterConfiguration::from_config_document(&explicit_before)
        .expect("explicit before_correction parses");
    assert!(!before.bypass_slot0_selector);
    assert_eq!(before.pre_edge_logit_softcap(), Some(30.0));
    assert_eq!(before.post_edge_logit_softcap(), None);

    // Negative: missing sliding_window without layer_types must fail closed.
    let mut missing_window = temet_doc;
    missing_window
        .as_object_mut()
        .unwrap()
        .remove("sliding_window");
    assert_eq!(
        DFlashDrafterConfiguration::from_config_document(&missing_window),
        Err(DFlashDrafterConfigurationError::Field {
            field: "layer_types"
        })
    );
}
