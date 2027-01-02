use super::recognizes_inkling2_model_type;

/// The least of a pack's `config.json` discovery reads.
const PACK_CONFIG: &str =
    r#"{"model_type": "inkling2_loop", "text_config": {"model_max_length": 1048576}}"#;
/// The same pack with a vision tower.
const PACK_CONFIG_WITH_TOWER: &str = r#"{"model_type": "inkling2_loop", "text_config": {"model_max_length": 1048576}, "vision_config": {"hidden_size": 1024}}"#;

#[test]
fn should_recognize_only_this_familys_model_type() {
    assert!(recognizes_inkling2_model_type(Some("inkling2_loop")));
    assert!(!recognizes_inkling2_model_type(Some("qwen3_5")));
    assert!(!recognizes_inkling2_model_type(None));
}

/// A folder holding the pack fixture's config and stand-ins for the files
/// discovery looks for. The caller removes it.
fn pack_folder(folder_name: &str, with_tokenizer: bool) -> std::path::PathBuf {
    pack_folder_with_config(folder_name, with_tokenizer, PACK_CONFIG)
}

fn pack_folder_with_config(
    folder_name: &str,
    with_tokenizer: bool,
    pack_config: &str,
) -> std::path::PathBuf {
    let pack_directory = std::env::temp_dir().join(format!(
        "inkling2-discovery-{folder_name}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&pack_directory).expect("the pack folder is created");
    std::fs::write(pack_directory.join("config.json"), pack_config).expect("config is written");
    std::fs::write(pack_directory.join("model.safetensors.index.json"), "{}")
        .expect("the weight index is written");
    std::fs::write(
        pack_directory.join("model-00001-of-00001.safetensors"),
        [0_u8; 5],
    )
    .expect("a weight file is written");
    if with_tokenizer {
        std::fs::write(pack_directory.join("tokenizer.json"), "{}")
            .expect("the tokenizer is written");
    }
    pack_directory
}

#[test]
fn should_discover_a_text_model_with_the_packs_own_context_and_size() {
    let pack_directory = pack_folder("complete", true);
    let discovered =
        crate::families::inkling2::discover_inkling2_model(&pack_directory, "publisher/pack");
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
    let discovered = discovered.expect("a complete folder is discovered");
    assert_eq!(discovered.model_size_bytes, 5);
    let crate::ModelCapabilities::Chat(chat) = discovered.capabilities else {
        panic!("Inkling 2 is a chat model");
    };
    assert_eq!(chat.context_window, 1_048_576);
    assert_eq!(chat.max_input_tokens, 1_048_575);
    // Only what the engine serves is advertised (issue #2775).
    assert!(chat.supports_reasoning);
    assert!(chat.supports_tool_calls);
    // This pack has no vision tower, so it takes no pictures.
    assert!(!chat.supports_vision);
}

#[test]
fn should_not_discover_a_folder_without_its_tokenizer() {
    let pack_directory = pack_folder("no-tokenizer", false);
    let discovered =
        crate::families::inkling2::discover_inkling2_model(&pack_directory, "publisher/pack");
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
    assert!(discovered.is_none());
}

#[test]
fn should_not_discover_a_pack_that_states_no_usable_context_length() {
    let pack_directory = pack_folder("no-context", true);
    std::fs::write(
        pack_directory.join("config.json"),
        r#"{"model_type": "inkling2_loop", "text_config": {"model_max_length": 1}}"#,
    )
    .expect("config is rewritten");
    let discovered =
        crate::families::inkling2::discover_inkling2_model(&pack_directory, "publisher/pack");
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
    assert!(discovered.is_none());
}

#[test]
fn should_advertise_pictures_only_for_a_pack_with_a_vision_tower() {
    let pack_directory = pack_folder_with_config("with-tower", true, PACK_CONFIG_WITH_TOWER);
    let discovered =
        crate::families::inkling2::discover_inkling2_model(&pack_directory, "publisher/pack");
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
    let crate::ModelCapabilities::Chat(chat) =
        discovered.expect("the pack is discovered").capabilities
    else {
        panic!("an Inkling 2 pack is a chat model");
    };
    assert!(chat.supports_vision);
}

#[test]
fn should_include_ane_vision_sidecar_bytes_and_mix_manifest_digest_into_revision() {
    use artifact_validation::qwen_ane_manifests::{
        QWEN_ANE_VISION_FORMAT_VERSION, QWEN_ANE_VISION_MANIFEST_FILE_NAME,
        QwenAneVisionAttentionTiling, QwenAneVisionManifest, QwenAneVisionWeightEncoding,
    };
    let pack_directory = pack_folder_with_config("with-ane-vision", true, PACK_CONFIG_WITH_TOWER);
    let baseline = crate::families::inkling2::discover_inkling2_model(
        &pack_directory,
        "publisher/pack",
    )
    .expect("baseline discovers");

    // Create minimal valid sidecar files required by QwenAneVisionManifest validation.
    let package_dir = pack_directory.join("vision_tower.mlpackage");
    std::fs::create_dir_all(&package_dir).expect("create package dir");
    std::fs::write(package_dir.join("Manifest.json"), b"{}").expect("write manifest");
    std::fs::write(pack_directory.join("vision_pos_embed.bin"), [0_u8; 64])
        .expect("write pos embed");
    let manifest = QwenAneVisionManifest {
        format_version: QWEN_ANE_VISION_FORMAT_VERSION,
        source_revision: baseline.revision.clone(),
        vision_package_file: "vision_tower.mlpackage".to_owned(),
        compiled_vision_tower_file: None,
        pos_embed_file: "vision_pos_embed.bin".to_owned(),
        depth: 23,
        hidden_channels: 1024,
        head_count: 16,
        logical_intermediate_channels: 4096,
        padded_intermediate_channels: 4096,
        output_channels: 2048,
        layer_norm_epsilon: 1e-5,
        position_embedding_grid_side: 32,
        patch_size: 20,
        temporal_patch_size: 1,
        spatial_merge_size: 2,
        in_channels: 3,
        patch_buckets: vec![256, 576, 1024, 2304, 4096],
        weight_encoding: QwenAneVisionWeightEncoding::Fp16,
        attention_tiling: QwenAneVisionAttentionTiling::SplitHead4dQueryTiled,
        contraction_part_width: 2048,
        content_sha256: "a".repeat(64),
    };
    let manifest_bytes = serde_json::to_vec(&manifest).expect("serialize manifest");
    std::fs::write(
        pack_directory.join(QWEN_ANE_VISION_MANIFEST_FILE_NAME),
        &manifest_bytes,
    )
    .expect("write ane vision manifest");

    let with_ane = crate::families::inkling2::discover_inkling2_model(
        &pack_directory,
        "publisher/pack",
    )
    .expect("ane pack discovers");
    let revision_helper = crate::families::inkling2::pack_revision(&pack_directory);
    std::fs::remove_dir_all(&pack_directory).expect("cleanup");

    assert_ne!(
        with_ane.revision, baseline.revision,
        "ANE vision sidecar digest must isolate revision for astro_ssd_prompt_cache"
    );
    assert_eq!(with_ane.revision, revision_helper);
    assert!(
        with_ane.model_size_bytes > baseline.model_size_bytes,
        "ANE vision sidecar payload must be counted in model_size_bytes"
    );
}
