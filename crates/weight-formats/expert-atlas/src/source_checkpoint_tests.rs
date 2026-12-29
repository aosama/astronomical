use std::collections::{BTreeMap, BTreeSet};

use super::{
    ShardIndexDocument, SourceExpertLayer, SourceTensor, VISION_BUNDLE_FILE_NAME,
    check_expert_layer, payload_span, routed_expert_layer_index, vision_sidecar_file_names,
};

fn shard_index_of(tensor_files: &[(&str, &str)]) -> ShardIndexDocument {
    ShardIndexDocument {
        weight_map: tensor_files
            .iter()
            .map(|(tensor_name, shard_file_name)| {
                ((*tensor_name).to_owned(), (*shard_file_name).to_owned())
            })
            .collect::<BTreeMap<_, _>>(),
    }
}

#[test]
fn should_classify_routed_expert_layer_indices_and_reject_empty_expert_layers() {
    assert_eq!(
        routed_expert_layer_index("language_model.model.layers.12.mlp.switch_mlp.gate_proj.weight"),
        Some(12)
    );
    assert_eq!(
        routed_expert_layer_index("model.layers.0.mlp.switch_mlp.down_proj.biases"),
        Some(0)
    );

    for non_routed_or_invalid_name in [
        "language_model.model.layers.3.mlp.shared_expert.gate_proj.weight",
        "language_model.model.layers.3.mlp.gate.weight",
        "language_model.model.embed_tokens.weight",
        "language_model.model.layers.x.mlp.switch_mlp.gate_proj.weight",
    ] {
        assert_eq!(routed_expert_layer_index(non_routed_or_invalid_name), None);
    }

    let empty_expert_layer = SourceExpertLayer {
        layer_index: 0,
        expert_tensors: vec![SourceTensor {
            tensor_name: "model.layers.0.mlp.switch_mlp.gate_proj.weight".to_owned(),
            shard_file_name: "model-00001.safetensors".to_owned(),
            dtype: "U32".to_owned(),
            shape: vec![4, 0],
            payload_file_offset: 1_024,
            payload_byte_count: 0,
        }],
    };
    assert!(check_expert_layer(&empty_expert_layer, 4).is_err());
}

#[test]
fn should_resolve_dedicated_vision_sidecars_and_skip_text_only_checkpoints() {
    for dedicated_vision_file in [VISION_BUNDLE_FILE_NAME, "model-vision.safetensors"] {
        let valid_index = shard_index_of(&[
            (
                "language_model.model.embed_tokens.weight",
                "model-00001.safetensors",
            ),
            (
                "vision_tower.blocks.0.attn.proj.bias",
                dedicated_vision_file,
            ),
            ("model.visual.merger.norm.bias", dedicated_vision_file),
        ]);
        assert_eq!(
            vision_sidecar_file_names(&valid_index, true),
            Ok(BTreeSet::from([dedicated_vision_file.to_owned()]))
        );
    }

    let text_only_index = shard_index_of(&[(
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight",
        "model-00001.safetensors",
    )]);
    assert_eq!(
        vision_sidecar_file_names(&text_only_index, false),
        Ok(BTreeSet::new())
    );
    assert!(vision_sidecar_file_names(&text_only_index, true).is_err());
}

#[test]
fn should_refuse_mixed_split_or_escaping_vision_tower_files() {
    let mixed_language_shard = shard_index_of(&[
        (
            "language_model.model.embed_tokens.weight",
            "model-00001.safetensors",
        ),
        (
            "vision_tower.blocks.0.attn.proj.bias",
            "model-00001.safetensors",
        ),
    ]);
    assert!(
        vision_sidecar_file_names(&mixed_language_shard, true)
            .expect_err("mixed language shard must fail")
            .contains("beside the vision tower")
    );

    let mixed_vision_bundle = shard_index_of(&[
        (
            "language_model.model.embed_tokens.weight",
            VISION_BUNDLE_FILE_NAME,
        ),
        (
            "vision_tower.blocks.0.attn.proj.bias",
            VISION_BUNDLE_FILE_NAME,
        ),
    ]);
    assert!(vision_sidecar_file_names(&mixed_vision_bundle, true).is_err());

    let split_vision_shards = shard_index_of(&[
        (
            "vision_tower.blocks.0.attn.proj.bias",
            "model-vision-1.safetensors",
        ),
        (
            "vision_tower.merger.norm.bias",
            "model-vision-2.safetensors",
        ),
    ]);
    assert!(
        vision_sidecar_file_names(&split_vision_shards, true)
            .expect_err("split vision tower must fail")
            .contains("split over 2 files")
    );

    for escaping_vision_path in [
        "../model-vision.safetensors",
        "/tmp/model-vision.safetensors",
    ] {
        let escaping_index =
            shard_index_of(&[("vision_tower.merger.norm.bias", escaping_vision_path)]);
        assert!(
            vision_sidecar_file_names(&escaping_index, true)
                .expect_err("escaping vision path must fail")
                .contains("outside the model folder")
        );
    }
}

#[test]
fn should_compute_payload_file_spans_and_reject_inverted_or_overflowing_offsets() {
    assert_eq!(payload_span(1_000, [16, 48]), Some((1_016, 32)));
    assert_eq!(payload_span(1_000, [16, 16]), Some((1_016, 0)));
    assert_eq!(payload_span(1_000, [48, 16]), None);
    assert_eq!(payload_span(1_000, [u64::MAX - 10, u64::MAX]), None);
}
