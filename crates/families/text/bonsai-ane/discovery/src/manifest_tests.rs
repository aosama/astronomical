use super::{
    BONSAI_ANE_ARCHITECTURE, BONSAI_ANE_FORMAT_VERSION, BonsaiAneChunkEntry, BonsaiAneLayerKind,
    BonsaiAneManifest, BonsaiAneManifestError, function_name_for_width,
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
        rms_norm_epsilon: 1e-6,
        rotation_block_size: 128,
        rotary_pair_count: 32,
        rotary_base: 10_000_000.0,
        deltanet_head_count: 16,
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
