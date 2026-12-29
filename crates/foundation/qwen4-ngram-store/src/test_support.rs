//! Shared synthetic Qwen4 Layer-1 PLE N-gram checkpoint fixtures for tests.

use std::fs;
use std::path::Path;

use ngram_database_contract::{
    FactCompileStatus, FactInputShape, StoredNgramFact, TouchedRowRecord,
};
use serde_json::{Value, json};

use crate::config::Qwen4CheckpointConfig;
use crate::ngram_geometry::Qwen4NgramGeometry;

/// Writes a minimal valid 2-shard, 4-head Qwen4 N-gram checkpoint (`config.json` + `model.safetensors`).
#[must_use]
pub fn write_synthetic_qwen4_checkpoint(dir: &Path) -> Qwen4CheckpointConfig {
    let config_doc = json!({
        "model_type": "qwen4_moe",
        "quantization": { "bits": 4, "group_size": 64, "mode": "affine" },
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 280, "hidden_size": 256, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 64, "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4,
            "num_experts": 8, "num_experts_per_tok": 2,
            "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128,
            "hc_count": 4, "hc_lowrank": 32,
            "ple_layer_ids": [1], "ple_embed_dim": 512, "ple_conv_kernel_size": 4,
            "ngram_size": 3, "heads_per_ngram": 2, "split_ngram_parts": 2,
            "ngram_vocab_size_base": 32768, "make_ngram_vocab_size_divisible_by": 16,
            "eos_token_id": 270
        }
    });
    fs::write(dir.join("config.json"), config_doc.to_string()).expect("write config.json");
    let config = Qwen4CheckpointConfig::from_model_directory(dir).expect("parse config");
    let geometry = Qwen4NgramGeometry::from_config(&config);
    write_synthetic_ngram_safetensors(dir, &geometry);
    config
}

fn write_synthetic_ngram_safetensors(dir: &Path, geometry: &Qwen4NgramGeometry) {
    let mut payload = Vec::new();
    let mut header = serde_json::Map::new();
    let prefix = "language_model.model.layers.0.ple.ple_embedding";
    let mut push_tensor = |name: String, dtype: &str, shape: Vec<usize>, bytes: Vec<u8>| {
        let start = payload.len();
        payload.extend_from_slice(&bytes);
        header.insert(
            name,
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()] }),
        );
    };
    let mult_bytes: Vec<u8> = [23703573157769_i64, 20109073645365, 8052911324071]
        .iter()
        .flat_map(|val| val.to_le_bytes())
        .collect();
    let vocab_bytes: Vec<u8> = geometry
        .head_vocabulary_sizes()
        .iter()
        .flat_map(|&val| (val as i64).to_le_bytes())
        .collect();
    let offset_bytes: Vec<u8> = geometry
        .head_row_offsets()
        .iter()
        .flat_map(|&val| (val as i64).to_le_bytes())
        .collect();
    push_tensor(
        format!("{prefix}.layer_multipliers"),
        "I64",
        vec![3],
        mult_bytes,
    );
    push_tensor(
        format!("{prefix}.ngram_heads_vocab_sizes"),
        "I64",
        vec![4],
        vocab_bytes,
    );
    push_tensor(
        format!("{prefix}.ngram_heads_offsets"),
        "I64",
        vec![4],
        offset_bytes,
    );
    for shard_index in 0..geometry.shard_count() {
        let row_count = geometry.shard_row_count(shard_index) as usize;
        let stem = format!("{prefix}.ngram_embedding.shards.{shard_index}");
        push_tensor(
            format!("{stem}.weight"),
            "U32",
            vec![row_count, 16],
            vec![0x11_u8; row_count * 64],
        );
        push_tensor(
            format!("{stem}.scales"),
            "BF16",
            vec![row_count, 2],
            vec![0x3C_u8; row_count * 4],
        );
        push_tensor(
            format!("{stem}.biases"),
            "BF16",
            vec![row_count, 2],
            vec![0_u8; row_count * 4],
        );
    }
    let header_bytes = Value::Object(header).to_string().into_bytes();
    let mut full_file = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    full_file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    full_file.extend_from_slice(&header_bytes);
    full_file.extend_from_slice(&payload);
    fs::write(dir.join("model.safetensors"), full_file).expect("write model.safetensors");
}

/// Builds a single-row locked `StoredNgramFact` fixture for catalog and REST tests.
#[must_use]
pub fn build_sample_locked_fact(
    fact_id: u64,
    global_row_id: u64,
    pre_insert_sha256: String,
    active_sha256: String,
) -> StoredNgramFact {
    StoredNgramFact {
        id: fact_id,
        fact: FactInputShape::Triple {
            entity: "Valdoria".to_owned(),
            relation: "capital".to_owned(),
            value: "Aurelia".to_owned(),
        },
        revision: 1,
        target_probability: 0.99,
        compile_elapsed_ms: 100.0,
        compile_status: FactCompileStatus::Locked,
        verified_phrasings: Vec::new(),
        expression_provenance: None,
        locality_check: None,
        polish_attempts: 0,
        touched_rows: vec![TouchedRowRecord {
            global_row_id,
            shard_index: 0,
            shard_local_row: global_row_id,
            shard_file_name: "model.safetensors".to_owned(),
            weight_file_offset: 0,
            pre_insert_sha256,
            active_sha256,
        }],
        step_history: Vec::new(),
    }
}
