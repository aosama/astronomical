use serde_json::json;

use crate::ReasoningEffort;
use crate::families::qwen35::serves_vision;

use super::{
    QWEN4_EXP_MODEL_TYPE, QWEN4_HYBRID_MODEL_FAMILY, QWEN4_MOE_DEFAULT_REASONING_EFFORT,
    QWEN4_MOE_MODEL_TYPE, QWEN4_MOE_REASONING_EFFORTS, discover_qwen4_hybrid_model,
    is_qwen4_moe_config, native_reasoning_efforts, recognizes_qwen4_model_type,
};

fn write_test_file(dir: &std::path::Path, rel_path: &str, contents: &[u8]) {
    let path = dir.join(rel_path);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("parent dir");
    }
    std::fs::write(path, contents).expect("test file");
}

#[test]
fn should_recognize_only_qwen4_exp_and_qwen4_moe_model_types() {
    assert!(recognizes_qwen4_model_type(Some(QWEN4_EXP_MODEL_TYPE)));
    assert!(recognizes_qwen4_model_type(Some(QWEN4_MOE_MODEL_TYPE)));
    assert!(!recognizes_qwen4_model_type(None));
    assert!(!recognizes_qwen4_model_type(Some("")));
    assert!(!recognizes_qwen4_model_type(Some("qwen3_5")));
    assert!(!recognizes_qwen4_model_type(Some("qwen3_5_moe")));
    assert!(!recognizes_qwen4_model_type(Some("qwen4_exp_text")));
    assert!(!recognizes_qwen4_model_type(Some("qwen4_moe_text")));
}

#[test]
fn should_serve_qwen4_vision_towers_when_present() {
    assert!(serves_vision(true, &json!({"model_type": "qwen4_exp"})));
    assert!(serves_vision(true, &json!({"model_type": "qwen4_moe"})));
    assert!(!serves_vision(false, &json!({"model_type": "qwen4_moe"})));
}

#[test]
fn should_advertise_formal_reasoning_efforts_for_qwen4_moe_at_root_or_text_config() {
    for qwen4_config in [
        json!({"model_type": "qwen4_moe"}),
        json!({"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}),
        json!({"text_config": {"model_type": "qwen4_moe"}}),
    ] {
        assert!(is_qwen4_moe_config(&qwen4_config));
        let (reasoning_efforts, default_effort) = native_reasoning_efforts(&qwen4_config);
        assert_eq!(reasoning_efforts, QWEN4_MOE_REASONING_EFFORTS.to_vec());
        assert_eq!(
            reasoning_efforts,
            vec![
                ReasoningEffort::Off,
                ReasoningEffort::Low,
                ReasoningEffort::High,
                ReasoningEffort::Xhigh,
            ]
        );
        assert_eq!(default_effort, Some(QWEN4_MOE_DEFAULT_REASONING_EFFORT));
        assert_eq!(default_effort, Some(ReasoningEffort::High));
    }
}

#[test]
fn should_omit_formal_reasoning_efforts_for_qwen3_5_and_qwen4_exp_configs() {
    for non_qwen4_moe_config in [
        json!({"model_type": "qwen3_5"}),
        json!({"model_type": "qwen3_5_moe"}),
        json!({"model_type": "qwen3_5_moe_vision"}),
        json!({"model_type": "qwen4_exp"}),
        json!({"model_type": 42}),
        json!({}),
    ] {
        assert!(!is_qwen4_moe_config(&non_qwen4_moe_config));
        let (reasoning_efforts, default_effort) = native_reasoning_efforts(&non_qwen4_moe_config);
        assert!(reasoning_efforts.is_empty());
        assert_eq!(default_effort, None);
    }
}

#[test]
fn should_discover_qwen4_moe_directory_with_formal_reasoning_efforts() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_test_file(
        dir.path(),
        "config.json",
        br#"{"model_type":"qwen4_moe","text_config":{"max_position_embeddings":1048576}}"#,
    );
    write_test_file(dir.path(), "tiktoken.model", b"stub");
    write_test_file(dir.path(), "tokenizer_config.json", b"{}");
    write_test_file(
        dir.path(),
        "model.safetensors.index.json",
        br#"{"weight_map":{"model.embed_tokens.weight":"model-00001-of-00001.safetensors"}}"#,
    );
    write_test_file(dir.path(), "model-00001-of-00001.safetensors", b"01234567");

    let discovered = discover_qwen4_hybrid_model(dir.path(), "Qwen4-35B-A3B")
        .expect("qwen4_moe folder should discover");
    assert_eq!(discovered.model_family, QWEN4_HYBRID_MODEL_FAMILY);
    let crate::ModelCapabilities::Chat(caps) = discovered.capabilities else {
        panic!("qwen4_moe must discover as a chat model");
    };
    assert_eq!(caps.reasoning_efforts, QWEN4_MOE_REASONING_EFFORTS.to_vec());
    assert_eq!(
        caps.default_reasoning_effort,
        Some(QWEN4_MOE_DEFAULT_REASONING_EFFORT)
    );
}

#[test]
fn should_discover_hybrid_qwen4_model_with_ane_vision_sidecar_and_reject_mixed_vision_storage() {
    use artifact_validation::qwen_ane_manifests::{
        DEFAULT_QWEN_ANE_VISION_PATCH_BUCKETS, QWEN_ANE_VISION_FORMAT_VERSION,
        QWEN_ANE_VISION_MANIFEST_FILE_NAME,
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let config_json = json!({
        "model_type": "qwen4_moe",
        "text_config": { "model_type": "qwen4_moe", "max_position_embeddings": 262_144 },
        "vision_config": { "model_type": "qwen4_moe_vision", "depth": 27, "hidden_size": 1_152 }
    });
    write_test_file(
        dir.path(),
        "config.json",
        &serde_json::to_vec(&config_json).expect("cfg"),
    );
    write_test_file(dir.path(), "tokenizer.json", b"{}");
    write_test_file(
        dir.path(),
        "model-00001-of-00001.safetensors",
        &[0_u8; 1024],
    );
    write_test_file(
        dir.path(),
        "model.safetensors.index.json",
        br#"{"weight_map":{"language_model.model.embed_tokens.weight":"model-00001-of-00001.safetensors"}}"#,
    );
    let manifest_json = json!({
        "format_version": QWEN_ANE_VISION_FORMAT_VERSION,
        "source_revision": "abc123def456",
        "vision_package_file": "vision_tower.mlpackage",
        "pos_embed_file": "vision_pos_embed.bin",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
        "hidden_channels": 1152,
        "head_count": 16,
        "logical_intermediate_channels": 4304,
        "padded_intermediate_channels": 4352,
        "depth": 27,
        "output_channels": 2048,
        "layer_norm_epsilon": 1e-6,
        "position_embedding_grid_side": 48,
        "patch_buckets": DEFAULT_QWEN_ANE_VISION_PATCH_BUCKETS,
        "weight_encoding": "dyn_w8",
        "attention_tiling": "adaptive_sram",
        "contraction_part_width": 2048,
        "content_sha256": "0123456789abcdef"
    });
    write_test_file(
        dir.path(),
        QWEN_ANE_VISION_MANIFEST_FILE_NAME,
        &serde_json::to_vec(&manifest_json).expect("manifest"),
    );
    write_test_file(dir.path(), "vision_pos_embed.bin", &[0_u8; 64]);
    write_test_file(
        dir.path(),
        "vision_tower.mlpackage/Data/weights.bin",
        &[0_u8; 512],
    );

    let discovered = discover_qwen4_hybrid_model(dir.path(), "qwen4-hybrid-ane")
        .expect("hybrid model should discover");
    let crate::ModelCapabilities::Chat(caps) = discovered.capabilities else {
        panic!("expected chat capabilities");
    };
    assert!(caps.supports_vision);
    assert_eq!(discovered.model_size_bytes, 1024 + 64 + 512);
    assert!(discovered.revision.contains("-anevis-"));

    write_test_file(
        dir.path(),
        "model.safetensors.index.json",
        br#"{"weight_map":{"language_model.model.embed_tokens.weight":"model-00001-of-00001.safetensors","vision_tower.patch_embed.proj.weight":"model-00001-of-00001.safetensors"}}"#,
    );
    assert!(discover_qwen4_hybrid_model(dir.path(), "qwen4-hybrid-ane").is_none());
}
