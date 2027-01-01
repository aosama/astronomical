use std::fs;

use artifact_validation::qwen_ane_manifests::{
    QWEN_ANE_VISION_MANIFEST_FILE_NAME, QwenAneVisionManifest,
};
use serde_json::json;

use super::validate_ane_manifest_matches_vision_config;
use crate::qwen3_5_core::artifacts::Qwen3_5ArtifactError;
use crate::qwen3_5_core::vision::Qwen3_5VisionConfig;

fn qwen4_vision_config() -> Qwen3_5VisionConfig {
    let bytes = serde_json::to_vec(&json!({
        "vision_config": {
            "model_type": "qwen4_moe_vision",
            "depth": 27,
            "hidden_size": 1_152,
            "in_channels": 3,
            "intermediate_size": 4_304,
            "num_heads": 16,
            "num_position_embeddings": 2_304,
            "out_hidden_size": 2_048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "hidden_act": "gelu_pytorch_tanh"
        }
    }))
    .expect("vision config json");
    Qwen3_5VisionConfig::from_json_bytes(&bytes).expect("parse vision config")
}

fn manifest_from_json(depth: usize, logical_intermediate: usize) -> QwenAneVisionManifest {
    serde_json::from_value(json!({
        "format_version": 1,
        "source_revision": "rev123",
        "vision_package_file": "vision_tower.mlpackage",
        "pos_embed_file": "vision_pos_embed.bin",
        "depth": depth,
        "hidden_channels": 1_152,
        "head_count": 16,
        "logical_intermediate_channels": logical_intermediate,
        "padded_intermediate_channels": 4_352,
        "output_channels": 2_048,
        "layer_norm_epsilon": 1.0e-6,
        "position_embedding_grid_side": 48,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
        "patch_buckets": [256, 576, 1_024, 2_304, 4_096],
        "weight_encoding": "fp16",
        "attention_tiling": "query_tiled",
        "contraction_part_width": 2_048,
        "content_sha256": "abcdef0123456789"
    }))
    .expect("manifest fixture deserializes")
}

#[test]
fn should_accept_ane_vision_manifest_matching_qwen4_vision_config() {
    let config = qwen4_vision_config();
    let manifest = manifest_from_json(27, 4_304);
    validate_ane_manifest_matches_vision_config(&manifest, &config)
        .expect("matching manifest should pass validation");
}

#[test]
fn should_reject_ane_vision_manifest_with_mismatched_depth_or_intermediate_size() {
    let config = qwen4_vision_config();

    assert!(matches!(
        validate_ane_manifest_matches_vision_config(&manifest_from_json(24, 4_304), &config),
        Err(Qwen3_5ArtifactError::InvalidNeuralEngineVisionSidecar { .. })
    ));
    assert!(matches!(
        validate_ane_manifest_matches_vision_config(&manifest_from_json(27, 4_352), &config),
        Err(Qwen3_5ArtifactError::InvalidNeuralEngineVisionSidecar { .. })
    ));
}

#[test]
fn should_fail_closed_on_corrupt_ane_vision_manifest_file() {
    let directory = tempfile::tempdir().expect("tempdir");
    fs::write(
        directory.path().join(QWEN_ANE_VISION_MANIFEST_FILE_NAME),
        b"{not valid json",
    )
    .expect("write corrupt manifest");
    assert!(QwenAneVisionManifest::read_optional_from_directory(directory.path()).is_err());
}
