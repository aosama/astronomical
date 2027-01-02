use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use model_discovery::families::qwen4_hybrid::{
    QWEN_ANE_VISION_MANIFEST_FILE_NAME, QwenAneVisionAttentionTiling, QwenAneVisionManifest,
    QwenAneVisionWeightEncoding, discover_qwen4_hybrid_model,
};
use serde_json::{Map, Value, json};

use super::arguments::{PackageQwenAneVisionArguments, parse_qwen_ane_vision_arguments};
use super::packager::package_hybrid_qwen_ane_vision;
use super::safetensors_stripper::clone_language_model_without_gpu_vision;

fn write_minimal_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], Vec<u8>)]) {
    let mut header: BTreeMap<String, Value> = BTreeMap::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        let mut entry = Map::new();
        entry.insert("dtype".to_owned(), Value::String((*dtype).to_owned()));
        entry.insert(
            "shape".to_owned(),
            Value::Array(shape.iter().map(|&d| Value::from(d)).collect()),
        );
        entry.insert(
            "data_offsets".to_owned(),
            Value::Array(vec![Value::from(start), Value::from(end)]),
        );
        header.insert((*name).to_owned(), Value::Object(entry));
    }
    let header_bytes = serde_json::to_vec(&header).expect("serialize header");
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    fs::write(path, file_bytes).expect("write safetensors");
}

fn bf16_bytes(count: usize, value: f32) -> Vec<u8> {
    let bits = (value.to_bits() >> 16) as u16;
    let mut out = Vec::with_capacity(count * 2);
    for _ in 0..count {
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

type OwnedSyntheticTensor = (&'static str, &'static str, Vec<usize>, Vec<u8>);

fn write_owned_safetensors(path: &Path, tensors: &[OwnedSyntheticTensor]) {
    let borrowed: Vec<(&str, &str, &[usize], Vec<u8>)> = tensors
        .iter()
        .map(|(name, dtype, shape, bytes)| (*name, *dtype, shape.as_slice(), bytes.clone()))
        .collect();
    write_minimal_safetensors(path, &borrowed);
}

fn write_synthetic_qwen_config(
    directory: &Path,
    hidden: usize,
    intermediate: usize,
    out_hidden: usize,
) {
    fs::write(
        directory.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe",
                "max_position_embeddings": 65_536
            },
            "vision_config": {
                "model_type": "qwen4_moe_vision",
                "depth": 1,
                "hidden_size": hidden,
                "in_channels": 3,
                "intermediate_size": intermediate,
                "num_heads": 4,
                "num_position_embeddings": 16,
                "out_hidden_size": out_hidden,
                "patch_size": 2,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "hidden_act": "gelu_pytorch_tanh",
                "deepstack_visual_indexes": []
            }
        }))
        .expect("config"),
    )
    .expect("write config");
    fs::write(directory.join("tokenizer.json"), b"{}").expect("tokenizer");
    fs::write(
        directory.join(".astronomical-library-provenance.json"),
        b"{}",
    )
    .expect("provenance");
}

fn bf16_tensor(name: &'static str, shape: Vec<usize>, value: f32) -> OwnedSyntheticTensor {
    let count = shape.iter().product();
    (name, "BF16", shape, bf16_bytes(count, value))
}

fn synthetic_vision_tensors(
    hidden: usize,
    intermediate: usize,
    out_hidden: usize,
) -> Vec<OwnedSyntheticTensor> {
    let merger_in = hidden * 4;
    vec![
        bf16_tensor(
            "vision_tower.patch_embed.proj.weight",
            vec![hidden, 2, 2, 2, 3],
            0.02,
        ),
        bf16_tensor("vision_tower.patch_embed.proj.bias", vec![hidden], 0.0),
        bf16_tensor("vision_tower.pos_embed.weight", vec![16, hidden], 0.01),
        bf16_tensor("vision_tower.blocks.0.norm1.weight", vec![hidden], 1.0),
        bf16_tensor("vision_tower.blocks.0.norm1.bias", vec![hidden], 0.0),
        bf16_tensor(
            "vision_tower.blocks.0.attn.qkv.weight",
            vec![hidden * 3, hidden],
            0.02,
        ),
        bf16_tensor("vision_tower.blocks.0.attn.qkv.bias", vec![hidden * 3], 0.0),
        bf16_tensor(
            "vision_tower.blocks.0.attn.proj.weight",
            vec![hidden, hidden],
            0.02,
        ),
        bf16_tensor("vision_tower.blocks.0.attn.proj.bias", vec![hidden], 0.0),
        bf16_tensor("vision_tower.blocks.0.norm2.weight", vec![hidden], 1.0),
        bf16_tensor("vision_tower.blocks.0.norm2.bias", vec![hidden], 0.0),
        bf16_tensor(
            "vision_tower.blocks.0.mlp.linear_fc1.weight",
            vec![intermediate, hidden],
            0.02,
        ),
        bf16_tensor(
            "vision_tower.blocks.0.mlp.linear_fc1.bias",
            vec![intermediate],
            0.0,
        ),
        bf16_tensor(
            "vision_tower.blocks.0.mlp.linear_fc2.weight",
            vec![hidden, intermediate],
            0.02,
        ),
        bf16_tensor(
            "vision_tower.blocks.0.mlp.linear_fc2.bias",
            vec![hidden],
            0.0,
        ),
        bf16_tensor("vision_tower.merger.norm.weight", vec![hidden], 1.0),
        bf16_tensor("vision_tower.merger.norm.bias", vec![hidden], 0.0),
        bf16_tensor(
            "vision_tower.merger.linear_fc1.weight",
            vec![merger_in, merger_in],
            0.02,
        ),
        bf16_tensor("vision_tower.merger.linear_fc1.bias", vec![merger_in], 0.0),
        bf16_tensor(
            "vision_tower.merger.linear_fc2.weight",
            vec![out_hidden, merger_in],
            0.02,
        ),
        bf16_tensor("vision_tower.merger.linear_fc2.bias", vec![out_hidden], 0.0),
    ]
}

fn build_synthetic_multimodal_qwen_source(directory: &Path, dedicated_vision_shard: bool) {
    let hidden = 32_usize;
    let intermediate = 80_usize; // Unaligned (80 mod 64 == 16) to exercise 80 -> 128 padding.
    let out_hidden = 32_usize;
    write_synthetic_qwen_config(directory, hidden, intermediate, out_hidden);

    let lang_tensor: OwnedSyntheticTensor = (
        "language_model.model.embed_tokens.weight",
        "BF16",
        vec![8, 32],
        bf16_bytes(8 * 32, 0.25),
    );
    let vision_tensors = synthetic_vision_tensors(hidden, intermediate, out_hidden);

    let mut weight_map = Map::new();
    if dedicated_vision_shard {
        write_owned_safetensors(
            &directory.join("model-00001-of-00001.safetensors"),
            &[lang_tensor],
        );
        write_owned_safetensors(&directory.join("model-vision.safetensors"), &vision_tensors);
        weight_map.insert(
            "language_model.model.embed_tokens.weight".to_owned(),
            Value::String("model-00001-of-00001.safetensors".to_owned()),
        );
        for (name, _, _, _) in &vision_tensors {
            weight_map.insert(
                (*name).to_owned(),
                Value::String("model-vision.safetensors".to_owned()),
            );
        }
    } else {
        let mut combined = vec![lang_tensor];
        combined.extend(vision_tensors);
        write_owned_safetensors(
            &directory.join("model-00001-of-00001.safetensors"),
            &combined,
        );
        for (name, _, _, _) in &combined {
            weight_map.insert(
                (*name).to_owned(),
                Value::String("model-00001-of-00001.safetensors".to_owned()),
            );
        }
    }

    fs::write(
        directory.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&json!({
            "metadata": { "total_size": 100_000 },
            "weight_map": weight_map
        }))
        .expect("index"),
    )
    .expect("write index");
}

#[test]
fn should_parse_arguments_and_reject_missing_or_identical_directories() {
    assert!(parse_qwen_ane_vision_arguments(&[]).is_err());
    let same_dir = vec![
        "--source".to_owned(),
        "/tmp/model".to_owned(),
        "--output".to_owned(),
        "/tmp/model".to_owned(),
    ];
    assert!(parse_qwen_ane_vision_arguments(&same_dir).is_err());

    let defaults = parse_qwen_ane_vision_arguments(&[
        "--source".to_owned(),
        "/tmp/src".to_owned(),
        "--output".to_owned(),
        "/tmp/dst".to_owned(),
    ])
    .expect("minimal arguments should parse with empirical defaults");
    assert_eq!(defaults.weight_encoding, QwenAneVisionWeightEncoding::Fp16);
    assert_eq!(
        defaults.attention_tiling,
        QwenAneVisionAttentionTiling::SplitHead4dQueryTiled
    );

    let valid = parse_qwen_ane_vision_arguments(&[
        "--source".to_owned(),
        "/tmp/src".to_owned(),
        "--output".to_owned(),
        "/tmp/dst".to_owned(),
        "--encoding".to_owned(),
        "dyn-w8".to_owned(),
        "--buckets".to_owned(),
        "1024,256,576".to_owned(),
        "--tiling".to_owned(),
        "split-head".to_owned(),
        "--compile-for-host".to_owned(),
    ])
    .expect("valid arguments should parse");
    assert_eq!(valid.weight_encoding, QwenAneVisionWeightEncoding::DynW8);
    assert_eq!(valid.patch_buckets, vec![256, 576, 1_024]);
    assert_eq!(
        valid.attention_tiling,
        QwenAneVisionAttentionTiling::SplitHead4d
    );
    assert!(valid.compile_for_host);
}

#[test]
fn should_parse_pure_ane_attention_tiling_flags_and_reject_unknown_values() {
    for (flag_value, expected_tiling) in [
        (
            "split-head-query-tiled",
            QwenAneVisionAttentionTiling::SplitHead4dQueryTiled,
        ),
        (
            "split-head-4d-query-tiled",
            QwenAneVisionAttentionTiling::SplitHead4dQueryTiled,
        ),
        ("query-tiled", QwenAneVisionAttentionTiling::QueryTiled),
        ("adaptive", QwenAneVisionAttentionTiling::AdaptiveSram),
        ("untiled", QwenAneVisionAttentionTiling::Untiled),
    ] {
        let parsed = parse_qwen_ane_vision_arguments(&[
            "--source".to_owned(),
            "/tmp/src".to_owned(),
            "--output".to_owned(),
            "/tmp/dst".to_owned(),
            "--tiling".to_owned(),
            flag_value.to_owned(),
        ])
        .unwrap_or_else(|error| panic!("tiling {flag_value} should parse: {error}"));
        assert_eq!(parsed.attention_tiling, expected_tiling);
    }

    assert!(
        parse_qwen_ane_vision_arguments(&[
            "--source".to_owned(),
            "/tmp/src".to_owned(),
            "--output".to_owned(),
            "/tmp/dst".to_owned(),
            "--tiling".to_owned(),
            "unknown-tiling".to_owned(),
        ])
        .is_err()
    );
}

#[test]
fn should_package_hybrid_qwen4_model_stripping_dedicated_vision_shard_and_padding_intermediate() {
    let source = tempfile::tempdir().expect("source tempdir");
    let output = tempfile::tempdir().expect("output tempdir");
    build_synthetic_multimodal_qwen_source(source.path(), true);

    let args = PackageQwenAneVisionArguments {
        source_directory: source.path().to_path_buf(),
        output_directory: output.path().to_path_buf(),
        weight_encoding: QwenAneVisionWeightEncoding::DynW8,
        patch_buckets: vec![16, 32],
        attention_tiling: QwenAneVisionAttentionTiling::AdaptiveSram,
        contraction_part_width: 2_048,
        compile_for_host: false,
        verify_placement: false,
    };
    package_hybrid_qwen_ane_vision(&args).expect("hybrid packaging should succeed");

    // Dedicated GPU vision shard and provenance must be stripped.
    assert!(!output.path().join("model-vision.safetensors").exists());
    assert!(
        !output
            .path()
            .join(".astronomical-library-provenance.json")
            .exists()
    );
    assert!(
        output
            .path()
            .join(QWEN_ANE_VISION_MANIFEST_FILE_NAME)
            .is_file()
    );
    assert!(output.path().join("vision_tower.mlpackage").is_dir());
    assert!(output.path().join("vision_pos_embed.bin").is_file());

    let sidecar = QwenAneVisionManifest::read_optional_from_directory(output.path())
        .expect("read manifest")
        .expect("manifest present");
    assert_eq!(sidecar.manifest.logical_intermediate_channels, 80);
    assert_eq!(sidecar.manifest.padded_intermediate_channels, 128);
    assert_eq!(
        sidecar.manifest.weight_encoding,
        QwenAneVisionWeightEncoding::DynW8
    );

    let discovered =
        discover_qwen4_hybrid_model(output.path(), "qwen4-hybrid").expect("hybrid model discovers");
    let model_discovery::ModelCapabilities::Chat(caps) = discovered.capabilities else {
        panic!("expected chat capabilities");
    };
    assert!(caps.supports_vision);
    assert!(discovered.revision.contains("-anevis-"));
}

#[test]
fn should_rewrite_mixed_safetensors_shard_preserving_language_tensors_and_dropping_vision() {
    let source = tempfile::tempdir().expect("source tempdir");
    let output = tempfile::tempdir().expect("output tempdir");
    build_synthetic_multimodal_qwen_source(source.path(), false);

    let report = clone_language_model_without_gpu_vision(source.path(), output.path())
        .expect("mixed shard stripping should succeed");
    assert_eq!(report.omitted_vision_only_shards.len(), 0);
    assert_eq!(
        report.rewritten_mixed_shards,
        vec!["model-00001-of-00001.safetensors".to_owned()]
    );
    assert!(report.stripped_gpu_vision_bytes > 0);
    let source_len = fs::metadata(source.path().join("model-00001-of-00001.safetensors"))
        .unwrap()
        .len();
    let stripped_len = fs::metadata(output.path().join("model-00001-of-00001.safetensors"))
        .unwrap()
        .len();
    assert!(stripped_len < source_len);
}
