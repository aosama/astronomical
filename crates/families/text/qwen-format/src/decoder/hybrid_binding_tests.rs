use std::collections::BTreeMap;

use serde_json::json;
use text_generation::execution_error::TextExecutionError;

use super::collect_vision_locations;
use crate::TensorDtype;
use crate::artifacts::{Qwen3_5ShardIndex, tensor_spec};

fn synthetic_shard_index(weight_map: BTreeMap<&str, &str>) -> Qwen3_5ShardIndex {
    let index_json = json!({
        "metadata": { "total_size": 4096 },
        "weight_map": weight_map,
    });
    let index_bytes = serde_json::to_vec(&index_json).expect("index serializes");
    let profiles = [tensor_spec::qwen3_5_tensor_profile(
        "language_model.model.embed_tokens.weight".to_owned(),
        TensorDtype::ModelFloat,
        vec![16, 8],
    )];
    Qwen3_5ShardIndex::from_json_bytes(&index_bytes, &profiles).expect("shard index parses")
}

#[test]
fn should_resolve_vision_locations_across_embedded_and_vision_only_sidecar_shards() {
    // Positive + boundary: vision tensors split across a vision-only sidecar shard
    // (`vision_tower.safetensors`) and a mixed language+vision shard (`model-00001.safetensors`)
    // using unified `model.visual.*` stored naming.
    let mut weight_map = BTreeMap::new();
    weight_map.insert(
        "language_model.model.embed_tokens.weight",
        "model-00001.safetensors",
    );
    weight_map.insert(
        "vision_tower.blocks.0.attn.proj.bias",
        "vision_tower.safetensors",
    );
    weight_map.insert(
        "model.visual.merger.mlp.0.weight",
        "model-00001.safetensors",
    );
    let shard_index = synthetic_shard_index(weight_map);
    assert_eq!(
        shard_index.model_shard_file_names(),
        &["model-00001.safetensors".to_owned()]
    );
    assert_eq!(
        shard_index.vision_sidecar_file_names(),
        &["vision_tower.safetensors".to_owned()]
    );

    let combined_names: Vec<String> = [
        shard_index.model_shard_file_names(),
        shard_index.vision_sidecar_file_names(),
    ]
    .concat();
    let locations =
        collect_vision_locations(&shard_index, &combined_names).expect("combined shards resolve");
    let sidecar_loc = &locations["vision_tower.blocks.0.attn.proj.bias"];
    assert_eq!(sidecar_loc.source_file_position, 1);
    assert_eq!(
        sidecar_loc.stored_tensor_name,
        "vision_tower.blocks.0.attn.proj.bias"
    );
    let embedded_loc = &locations["vision_tower.merger.mlp.0.weight"];
    assert_eq!(embedded_loc.source_file_position, 0);
    assert_eq!(
        embedded_loc.stored_tensor_name,
        "model.visual.merger.mlp.0.weight"
    );

    // Negative: passing only language model shards without vision_sidecar_file_names
    // fails closed with `InvalidTensor`.
    let missing_sidecar =
        collect_vision_locations(&shard_index, shard_index.model_shard_file_names());
    assert!(matches!(
        missing_sidecar,
        Err(TextExecutionError::InvalidTensor { .. })
    ));
}
