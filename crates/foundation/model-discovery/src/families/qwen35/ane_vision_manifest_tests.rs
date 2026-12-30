use std::fs;

use serde_json::json;

use super::{
    DEFAULT_QWEN_ANE_VISION_PATCH_BUCKETS, QWEN_ANE_VISION_FORMAT_VERSION,
    QWEN_ANE_VISION_MANIFEST_FILE_NAME, QwenAneVisionAttentionTiling, QwenAneVisionManifest,
    QwenAneVisionManifestError, QwenAneVisionWeightEncoding,
};
use crate::families::qwen35::discover_qwen3_5_model;

fn valid_qwen4_manifest() -> QwenAneVisionManifest {
    QwenAneVisionManifest {
        format_version: QWEN_ANE_VISION_FORMAT_VERSION,
        source_revision: "abc123def456".to_owned(),
        vision_package_file: "vision_tower.mlpackage".to_owned(),
        compiled_vision_tower_file: None,
        pos_embed_file: "vision_pos_embed.bin".to_owned(),
        patch_size: 16,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        in_channels: 3,
        hidden_channels: 1_152,
        head_count: 16,
        logical_intermediate_channels: 4_304,
        padded_intermediate_channels: 4_352,
        depth: 27,
        output_channels: 2_048,
        layer_norm_epsilon: 1.0e-6,
        position_embedding_grid_side: 48,
        patch_buckets: DEFAULT_QWEN_ANE_VISION_PATCH_BUCKETS.to_vec(),
        weight_encoding: QwenAneVisionWeightEncoding::DynW8,
        attention_tiling: QwenAneVisionAttentionTiling::AdaptiveSram,
        contraction_part_width: 2_048,
        content_sha256: "0123456789abcdef".to_owned(),
    }
}

fn write_hybrid_vision_files(directory: &std::path::Path, manifest: &QwenAneVisionManifest) {
    fs::write(
        directory.join(QWEN_ANE_VISION_MANIFEST_FILE_NAME),
        serde_json::to_vec_pretty(manifest).expect("serialize manifest"),
    )
    .expect("write manifest");
    fs::write(directory.join(&manifest.pos_embed_file), vec![0_u8; 64]).expect("write pos_embed");
    let package_weights_dir = directory.join(&manifest.vision_package_file).join("Data");
    fs::create_dir_all(&package_weights_dir).expect("create package dir");
    fs::write(package_weights_dir.join("weight.bin"), vec![1_u8; 512]).expect("write weights");
}

#[test]
fn should_return_none_when_ane_vision_manifest_is_absent() {
    let directory = tempfile::tempdir().expect("tempdir");
    let outcome = QwenAneVisionManifest::read_optional_from_directory(directory.path())
        .expect("missing manifest is not an error");
    assert!(outcome.is_none());
}

#[test]
fn should_validate_and_measure_valid_qwen4_ane_vision_sidecar() {
    let directory = tempfile::tempdir().expect("tempdir");
    let manifest = valid_qwen4_manifest();
    write_hybrid_vision_files(directory.path(), &manifest);

    let sidecar = QwenAneVisionManifest::read_optional_from_directory(directory.path())
        .expect("valid manifest loads")
        .expect("sidecar present");

    assert_eq!(sidecar.manifest, manifest);
    assert_eq!(sidecar.manifest.max_patch_count(), 4_096);
    assert_eq!(sidecar.manifest.max_pixel_budget(), 4_096 * 16 * 16);
    assert_eq!(sidecar.sidecar_payload_bytes, 64 + 512);
    assert_eq!(sidecar.manifest_sha256.len(), 64);
    assert!(sidecar.bundled_compiled_model_path().is_none());
}

#[test]
fn should_reject_path_traversal_unsorted_buckets_and_missing_sidecar_files() {
    let directory = tempfile::tempdir().expect("tempdir");

    let mut traversal = valid_qwen4_manifest();
    traversal.vision_package_file = "../escape.mlpackage".to_owned();
    assert!(matches!(
        traversal.validate_for_directory(directory.path()),
        Err(QwenAneVisionManifestError::InvalidField {
            field: "vision_package_file",
            ..
        })
    ));

    let mut unsorted = valid_qwen4_manifest();
    unsorted.patch_buckets = vec![1_024, 576];
    assert!(matches!(
        unsorted.validate_for_directory(directory.path()),
        Err(QwenAneVisionManifestError::InvalidField {
            field: "patch_buckets",
            ..
        })
    ));

    let mut bad_padding = valid_qwen4_manifest();
    bad_padding.padded_intermediate_channels = 4_096;
    assert!(matches!(
        bad_padding.validate_for_directory(directory.path()),
        Err(QwenAneVisionManifestError::InvalidField {
            field: "padded_intermediate_channels",
            ..
        })
    ));

    let missing_files = valid_qwen4_manifest();
    assert!(matches!(
        missing_files.validate_for_directory(directory.path()),
        Err(QwenAneVisionManifestError::MissingArtifact { .. })
    ));
}

#[test]
fn should_discover_hybrid_qwen4_model_with_ane_vision_sidecar_and_reject_mixed_vision_storage() {
    let directory = tempfile::tempdir().expect("tempdir");
    fs::write(
        directory.path().join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe",
                "max_position_embeddings": 262_144
            },
            "vision_config": {
                "model_type": "qwen4_moe_vision",
                "depth": 27,
                "hidden_size": 1_152
            }
        }))
        .expect("config"),
    )
    .expect("write config");
    fs::write(directory.path().join("tokenizer.json"), b"{}").expect("tokenizer");
    fs::write(
        directory.path().join("model-00001-of-00001.safetensors"),
        vec![0_u8; 1_024],
    )
    .expect("shard");
    fs::write(
        directory.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({
            "weight_map": {
                "language_model.model.embed_tokens.weight": "model-00001-of-00001.safetensors"
            }
        }))
        .expect("index"),
    )
    .expect("write index");

    let manifest = valid_qwen4_manifest();
    write_hybrid_vision_files(directory.path(), &manifest);

    let discovered = discover_qwen3_5_model(directory.path(), "qwen4-hybrid-ane")
        .expect("hybrid model should discover");
    let crate::ModelCapabilities::Chat(chat_caps) = discovered.capabilities else {
        panic!("expected chat capabilities");
    };
    assert!(chat_caps.supports_vision);
    assert_eq!(discovered.model_size_bytes, 1_024 + 64 + 512);
    assert!(discovered.revision.contains("-anevis-"));

    // Mixing safetensors vision tensors with an ANE vision sidecar must fail closed.
    fs::write(
        directory.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({
            "weight_map": {
                "language_model.model.embed_tokens.weight": "model-00001-of-00001.safetensors",
                "vision_tower.patch_embed.proj.weight": "model-00001-of-00001.safetensors"
            }
        }))
        .expect("mixed index"),
    )
    .expect("write mixed index");
    assert!(
        discover_qwen3_5_model(directory.path(), "qwen4-hybrid-ane").is_none(),
        "ambiguous mixed safetensors + ANE vision model must not discover"
    );
}
