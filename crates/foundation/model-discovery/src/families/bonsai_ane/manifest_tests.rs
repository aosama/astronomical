use super::{
    BONSAI_ANE_ARCHITECTURE, BONSAI_ANE_FORMAT_VERSION, BonsaiAneChunkEntry,
    BonsaiAneDrafterAttentionKind, BonsaiAneDrafterManifest, BonsaiAneLayerKind, BonsaiAneManifest,
    BonsaiAneManifestError, function_name_for_width, function_name_for_width_and_tier,
    verify_function_name_for_width_and_tier,
};

pub(crate) fn sample_manifest() -> BonsaiAneManifest {
    BonsaiAneManifest {
        format_version: BONSAI_ANE_FORMAT_VERSION,
        architecture: BONSAI_ANE_ARCHITECTURE.to_owned(),
        model_name: "Ternary-Bonsai-2-2B-ANE".to_owned(),
        hidden_channels: 2048,
        intermediate_channels: 6144,
        vocabulary_size: 248_320,
        lexicon_slice_count: 16,
        context_slots: 8192,
        bank_slots: None,
        context_tiers: Vec::new(),
        rms_norm_epsilon: 1e-6,
        rotation_block_size: 128,
        rotary_pair_count: 32,
        rotary_base: 10_000_000.0,
        deltanet_head_count: 16,
        deltanet_key_head_count: None,
        deltanet_key_dimension: 128,
        deltanet_value_dimension: 128,
        deltanet_conv_kernel_width: 4,
        deltanet_recurrence_chunk_tokens: 64,
        attention_query_heads: 8,
        attention_key_value_heads: 2,
        attention_head_dimension: 256,
        attention_rotary_dimension: 64,
        function_widths: vec![128, 64, 16, 1],
        publish_recurrence_output_for_multi_token: true,
        output_head_file: "output_head.mlmodelc".to_owned(),
        embed_tokens_file: "embed_tokens.bin".to_owned(),
        tied_output_head: true,
        lm_head_file: None,
        chunks: vec![BonsaiAneChunkEntry {
            file_name: "chunk_00.mlmodelc".to_owned(),
            layer_kinds: vec![
                BonsaiAneLayerKind::Deltanet,
                BonsaiAneLayerKind::Deltanet,
                BonsaiAneLayerKind::Deltanet,
                BonsaiAneLayerKind::Attention,
            ],
        }],
        vision: None,
        drafter: None,
        core_ai: None,
    }
}

#[test]
fn should_round_trip_valid_manifest_and_name_functions() {
    let manifest = sample_manifest();
    let directory = tempfile::tempdir().unwrap();
    manifest.write_to_directory(directory.path()).unwrap();
    let reloaded = BonsaiAneManifest::read_from_directory(directory.path()).unwrap();
    assert_eq!(reloaded, manifest);
    assert_eq!(reloaded.total_layer_count(), 4);
    assert_eq!(function_name_for_width(128), "prompt_128");
    assert_eq!(function_name_for_width(1), "reply_1");
}

#[test]
fn should_reject_path_traversal_wrong_version_and_missing_width_one() {
    let mut bad_path = sample_manifest();
    bad_path.output_head_file = "../escape.mlmodelc".to_owned();
    assert!(matches!(
        bad_path.validate(),
        Err(BonsaiAneManifestError::UnsafeFileName { .. })
    ));

    let mut bad_version = sample_manifest();
    bad_version.format_version = 99;
    assert!(matches!(
        bad_version.validate(),
        Err(BonsaiAneManifestError::UnsupportedVersion { version: 99 })
    ));

    let mut missing_reply = sample_manifest();
    missing_reply.function_widths = vec![128, 64];
    assert!(matches!(
        missing_reply.validate(),
        Err(BonsaiAneManifestError::InvalidField { .. })
    ));
}

#[test]
fn should_validate_optional_vision_manifest_fields() {
    let mut with_vision = sample_manifest();
    let vision_json = r#"{
        "vision_tower_file": "vision_tower.mlmodelc",
        "pos_embed_file": "vision_pos_embed.bin",
        "patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2,
        "in_channels": 3, "hidden_channels": 1024, "head_count": 16,
        "intermediate_channels": 4096, "depth": 24, "output_channels": 2048,
        "layer_norm_epsilon": 1e-6, "position_embedding_grid_side": 48,
        "patch_buckets": [256, 576, 1024], "image_pad_token_id": 248056
    }"#;
    with_vision.vision = Some(serde_json::from_str(vision_json).unwrap());
    assert!(with_vision.validate().is_ok());

    with_vision.vision.as_mut().unwrap().patch_buckets = vec![255];
    assert!(matches!(
        with_vision.validate(),
        Err(BonsaiAneManifestError::InvalidField { .. })
    ));

    with_vision.vision.as_mut().unwrap().patch_buckets = vec![256];
    with_vision.vision.as_mut().unwrap().vision_tower_file = "../escape.mlmodelc".to_owned();
    assert!(matches!(
        with_vision.validate(),
        Err(BonsaiAneManifestError::UnsafeFileName { .. })
    ));
}

#[test]
fn should_validate_and_name_tiered_long_context_manifest_fields() {
    let mut tiered = sample_manifest();
    tiered.context_slots = 131_072;
    tiered.bank_slots = Some(8_192);
    tiered.context_tiers = vec![8_192, 16_384, 32_768, 65_536, 131_072];
    assert!(tiered.validate().is_ok());
    assert_eq!(tiered.effective_bank_slots(), 8_192);
    assert_eq!(tiered.archive_banks_for_tier(8_192), 0);
    assert_eq!(tiered.archive_banks_for_tier(65_536), 7);
    assert_eq!(tiered.archive_banks_for_tier(131_072), 15);
    assert_eq!(function_name_for_width_and_tier(1, 8_192, 8_192), "reply_1");
    assert_eq!(
        function_name_for_width_and_tier(128, 8_192, 8_192),
        "prompt_128"
    );
    assert_eq!(
        function_name_for_width_and_tier(1, 131_072, 8_192),
        "reply_1_ctx131072"
    );
    assert_eq!(
        function_name_for_width_and_tier(128, 65_536, 8_192),
        "prompt_128_ctx65536"
    );

    // Reject oversized bank_slots (> 16,384 ANE axis limit) and mismatched last tier.
    let mut oversized_bank = tiered.clone();
    oversized_bank.bank_slots = Some(32_768);
    oversized_bank.context_tiers = vec![32_768, 131_072];
    assert!(matches!(
        oversized_bank.validate(),
        Err(BonsaiAneManifestError::InvalidField { .. })
    ));

    let mut mismatched_max = tiered;
    mismatched_max.context_slots = 65_536;
    assert!(matches!(
        mismatched_max.validate(),
        Err(BonsaiAneManifestError::InvalidField { .. })
    ));
}

#[test]
fn should_validate_grouped_deltanet_and_untied_lm_head_manifest_fields() {
    let mut manifest = sample_manifest();
    manifest.model_name = "Ternary-Bonsai-2-9B-ANE".to_owned();
    manifest.hidden_channels = 4096;
    manifest.intermediate_channels = 12288;
    manifest.rotation_block_size = 4096;
    manifest.deltanet_head_count = 32;
    manifest.deltanet_key_head_count = Some(16);
    manifest.tied_output_head = false;
    manifest.lm_head_file = Some("lm_head.bin".to_owned());
    assert!(manifest.validate().is_ok());
    assert_eq!(manifest.effective_deltanet_key_head_count(), 16);

    let directory = tempfile::tempdir().unwrap();
    manifest.write_to_directory(directory.path()).unwrap();
    let reloaded = BonsaiAneManifest::read_from_directory(directory.path()).unwrap();
    assert_eq!(reloaded, manifest);

    let mut bad_key_heads = manifest.clone();
    bad_key_heads.deltanet_key_head_count = Some(12);
    assert!(matches!(
        bad_key_heads.validate(),
        Err(BonsaiAneManifestError::InvalidField { .. })
    ));

    let mut bad_lm_head_path = manifest;
    bad_lm_head_path.lm_head_file = Some("../lm_head.bin".to_owned());
    assert!(matches!(
        bad_lm_head_path.validate(),
        Err(BonsaiAneManifestError::UnsafeFileName { .. })
    ));
}

#[test]
fn should_validate_optional_dflash_drafter_manifest_and_compute_chunk_tap_masks() {
    let mut manifest = sample_manifest();
    manifest.drafter = Some(BonsaiAneDrafterManifest {
        drafter_file: "drafter.mlmodelc".to_owned(),
        selector_codebooks_file: Some("selector_codebooks.bin".to_owned()),
        block_size: 8,
        mask_token_id: 248_077,
        hidden_channels: 2048,
        intermediate_channels: 6144,
        attention_heads: 16,
        key_value_heads: 4,
        head_dimension: 128,
        sliding_window: 2048,
        kv_slot_count: 2304,
        ingest_context_width: 64,
        layer_attention: vec![
            BonsaiAneDrafterAttentionKind::SlidingWindow,
            BonsaiAneDrafterAttentionKind::Full,
        ],
        block_is_causal: false,
        conv_kernel_size: 2,
        conv_group_size: 16,
        selector_rank: Some(256),
        selector_top_k: 16,
        target_layer_ids: vec![1, 3],
        rms_norm_epsilon: 1e-6,
        rope_theta: 10_000_000.0,
    });
    assert!(manifest.validate().is_ok());
    assert_eq!(manifest.chunk_draft_tap_layer_mask(0), (1 << 1) | (1 << 3));
    assert_eq!(
        verify_function_name_for_width_and_tier(8, 8192, 8192),
        "verify_8"
    );
    assert_eq!(
        verify_function_name_for_width_and_tier(8, 16384, 8192),
        "verify_8_ctx16384"
    );

    // Negative: out-of-range target layer id and unsafe drafter path.
    let mut bad_tap = manifest.clone();
    bad_tap.drafter.as_mut().unwrap().target_layer_ids = vec![1, 99];
    assert!(matches!(
        bad_tap.validate(),
        Err(BonsaiAneManifestError::InvalidField { .. })
    ));

    let mut bad_path = manifest;
    bad_path.drafter.as_mut().unwrap().drafter_file = "../drafter.mlmodelc".to_owned();
    assert!(matches!(
        bad_path.validate(),
        Err(BonsaiAneManifestError::UnsafeFileName { .. })
    ));
}

#[test]
fn should_select_16k_default_startup_tier_when_declared_and_fallback_to_bank_slots() {
    let single_8k = sample_manifest();
    assert_eq!(single_8k.default_startup_tier_slots(), 8_192);

    let mut tiered_128k = sample_manifest();
    tiered_128k.context_slots = 131_072;
    tiered_128k.bank_slots = Some(8_192);
    tiered_128k.context_tiers = vec![8_192, 16_384, 32_768, 65_536, 131_072];
    assert_eq!(tiered_128k.default_startup_tier_slots(), 16_384);

    let mut tiny_tiered = sample_manifest();
    tiny_tiered.context_slots = 64;
    tiny_tiered.bank_slots = Some(16);
    tiny_tiered.context_tiers = vec![16, 32, 64];
    assert_eq!(tiny_tiered.default_startup_tier_slots(), 32);
}
