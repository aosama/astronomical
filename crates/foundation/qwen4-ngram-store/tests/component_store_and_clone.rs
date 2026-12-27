//! Component tests for SafeTensors positional row I/O, SHA-256 catalog backups,
//! isolated writable checkpoint cloning, and zero-GPU disk `SELECT` / `DELETE`.

use std::fs;
use std::path::Path;

use ngram_database_contract::{
    FactCompileStatus, FactInputShape, StoredNgramFact, TouchedRowRecord, WhereClause,
};
use qwen4_ngram_store::catalog::{NgramCatalogStore, sha256_of_row_bytes};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::disk_inspector::{
    DiskDeleteOutcome, Qwen4DiskNgramInspector, try_delete_facts_on_disk,
};
use qwen4_ngram_store::ngram_geometry::Qwen4NgramGeometry;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;
use qwen4_ngram_store::safetensors_index::SafetensorsShardMap;
use qwen4_ngram_store::writable_clone::WritableCloneSlot;
use serde_json::json;
use tempfile::tempdir;

fn write_synthetic_qwen4_checkpoint(directory: &Path) -> Qwen4CheckpointConfig {
    let config_doc = json!({
        "model_type": "qwen4_moe",
        "quantization": { "bits": 4, "group_size": 64, "mode": "affine" },
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 1024,
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "hc_count": 4,
            "hc_lowrank": 32,
            "ple_layer_ids": [1],
            "ple_embed_dim": 512,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "split_ngram_parts": 2,
            "ngram_vocab_size_base": 30,
            "make_ngram_vocab_size_divisible_by": 16,
            "eos_token_id": 100
        }
    });
    fs::write(directory.join("config.json"), config_doc.to_string()).expect("write config.json");
    let config = Qwen4CheckpointConfig::from_model_directory(directory).expect("parse config");
    let geometry = Qwen4NgramGeometry::from_config(&config);
    build_synthetic_safetensors(directory, &geometry);
    config
}

fn build_synthetic_safetensors(directory: &Path, geometry: &Qwen4NgramGeometry) {
    let mut payload = Vec::new();
    let mut header = serde_json::Map::new();
    let mut add_tensor = |name: &str, dtype: &str, shape: Vec<usize>, bytes: &[u8]| {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let stop = payload.len();
        header.insert(
            name.to_owned(),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, stop] }),
        );
    };
    let encode_u64_slice = |items: &[u64]| -> Vec<u8> {
        let mut raw = Vec::with_capacity(items.len() * 8);
        for &entry in items {
            raw.extend_from_slice(&(entry as i64).to_le_bytes());
        }
        raw
    };
    let mult_bytes = encode_u64_slice(&[3, 5, 7]);
    let vocab_bytes = encode_u64_slice(geometry.head_vocabulary_sizes());
    let off_bytes = encode_u64_slice(geometry.head_row_offsets());
    let prefix = "language_model.model.layers.0.ple.ple_embedding";
    add_tensor(
        &format!("{prefix}.layer_multipliers"),
        "I64",
        vec![3],
        &mult_bytes,
    );
    add_tensor(
        &format!("{prefix}.ngram_heads_vocab_sizes"),
        "I64",
        vec![4],
        &vocab_bytes,
    );
    add_tensor(
        &format!("{prefix}.ngram_heads_offsets"),
        "I64",
        vec![4],
        &off_bytes,
    );
    for shard_index in 0..geometry.shard_count() {
        let row_count = geometry.shard_row_count(shard_index) as usize;
        let stem = format!("{prefix}.ngram_embedding.shards.{shard_index}");
        add_tensor(
            &format!("{stem}.weight"),
            "U32",
            vec![row_count, 16],
            &vec![0_u8; row_count * 64],
        );
        add_tensor(
            &format!("{stem}.scales"),
            "BF16",
            vec![row_count, 2],
            &vec![0_u8; row_count * 4],
        );
        add_tensor(
            &format!("{stem}.biases"),
            "BF16",
            vec![row_count, 2],
            &vec![0_u8; row_count * 4],
        );
    }
    let header_bytes = serde_json::Value::Object(header).to_string().into_bytes();
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    fs::write(directory.join("model.safetensors"), file_bytes).expect("write model.safetensors");
}

#[test]
fn should_keep_base_checkpoint_untouched_while_mutating_and_restoring_writable_clone() {
    let temp = tempdir().expect("tempdir");
    let base_dir = temp.path().join("base_qwen4");
    let state_dir = temp.path().join("state");
    fs::create_dir_all(&base_dir).expect("create base dir");
    let base_config = write_synthetic_qwen4_checkpoint(&base_dir);
    let base_safetensors_before = fs::read(base_dir.join("model.safetensors")).expect("read base");

    let slot = WritableCloneSlot::resolve(&state_dir, "org/qwen4-test", &base_dir);
    assert!(!slot.is_writable_clone_ready());
    assert_eq!(slot.effective_serving_directory(), base_dir);

    // Inspection before cloning reads directly from the pristine base checkpoint.
    let initial_inspector =
        Qwen4DiskNgramInspector::open_readonly(slot.clone()).expect("readonly inspector");
    let initial_overview = initial_inspector.overview(false);
    assert_eq!(initial_overview.active_fact_count, 0);
    assert!(!initial_overview.writable_clone_ready);

    // Materialize writable clone and mutate row 42 inside the clone.
    let (clone_dir, fact_id) = mutate_row_42_in_writable_clone(&slot, &base_config);

    // Base checkpoint MUST remain 100% byte-for-byte identical!
    let base_safetensors_after =
        fs::read(base_dir.join("model.safetensors")).expect("re-read base");
    assert_eq!(base_safetensors_before, base_safetensors_after);

    // Serving directory now routes to the writable clone while active facts exist.
    assert_eq!(slot.effective_serving_directory(), clone_dir);
    let post_inspector = Qwen4DiskNgramInspector::open_readonly(slot.clone()).expect("reopen");
    let selected = post_inspector
        .select_verified_facts(&WhereClause::default())
        .expect("select facts");
    assert_eq!(selected.len(), 1);
    assert!(selected[0].all_disk_rows_intact);
    assert!(selected[0].live_mean_row_l2_norm > 5.0);

    // Pure-disk DELETE restores exact pre-trained bytes and routes serving back to base_dir.
    let delete_outcome = try_delete_facts_on_disk(
        &slot,
        &WhereClause {
            id: Some(fact_id),
            ..WhereClause::default()
        },
    )
    .expect("delete on disk");
    assert!(matches!(
        delete_outcome,
        DiskDeleteOutcome::CompletedOnDisk(_)
    ));
    assert_eq!(slot.effective_serving_directory(), base_dir);
    let clone_safetensors_restored =
        fs::read(clone_dir.join("model.safetensors")).expect("read restored clone");
    assert_eq!(base_safetensors_before, clone_safetensors_restored);
}

fn mutate_row_42_in_writable_clone(
    slot: &WritableCloneSlot,
    base_config: &Qwen4CheckpointConfig,
) -> (std::path::PathBuf, u64) {
    let clone_dir = slot.ensure_writable_clone().expect("ensure writable clone");
    assert!(slot.is_writable_clone_ready());
    let clone_map = SafetensorsShardMap::open(&clone_dir).expect("open clone shard map");
    let clone_store =
        NgramShardFileStore::open(base_config, &clone_map, true).expect("open writable store");
    let original_bytes = clone_store.read_raw_head_row(42).expect("read row 42");
    let mut catalog = NgramCatalogStore::load_or_empty(&slot.catalog_path).expect("load catalog");
    let pre_sha = catalog.ensure_original_backup(42, original_bytes);
    let custom_values: Vec<f32> = (0..128).map(|idx| (idx as f32 - 64.0) * 0.03).collect();
    let written_bytes = clone_store
        .quantize_and_write_head_row(42, &custom_values)
        .expect("write row 42");
    clone_store.sync_all().expect("sync clone");
    let inspected_after = clone_store.inspect_head_row(42).expect("inspect 42");
    let fact_id = catalog.allocate_id();
    catalog.facts.push(StoredNgramFact {
        id: fact_id,
        fact: FactInputShape::PhraseFact {
            phrase: "Project Zephyr".to_owned(),
            fact_text: "Port 9471 in Zurich".to_owned(),
        },
        revision: 2,
        target_probability: 0.96,
        compile_elapsed_ms: 420.0,
        compile_status: FactCompileStatus::Locked,
        verified_phrasings: Vec::new(),
        touched_rows: vec![TouchedRowRecord {
            global_row_id: 42,
            shard_index: inspected_after.coordinate.shard_index,
            shard_local_row: inspected_after.coordinate.shard_local_row,
            shard_file_name: inspected_after.shard_file_name,
            weight_file_offset: inspected_after.weight_file_offset,
            pre_insert_sha256: pre_sha,
            active_sha256: sha256_of_row_bytes(&written_bytes),
        }],
        step_history: Vec::new(),
    });
    catalog
        .save_atomic(&slot.catalog_path)
        .expect("save catalog");
    (clone_dir, fact_id)
}

#[test]
fn should_reject_out_of_bounds_rows_and_missing_delete_targets() {
    let temp = tempdir().expect("tempdir");
    let base_dir = temp.path().join("base_qwen4");
    let state_dir = temp.path().join("state");
    fs::create_dir_all(&base_dir).expect("create base dir");
    let _ = write_synthetic_qwen4_checkpoint(&base_dir);
    let slot = WritableCloneSlot::resolve(&state_dir, "org/qwen4-test", &base_dir);
    let inspector = Qwen4DiskNgramInspector::open_readonly(slot.clone()).expect("open");
    let past_end = inspector.overview(false).total_padded_rows;
    assert!(inspector.inspect_raw_row(past_end).is_err());
    assert!(
        try_delete_facts_on_disk(
            &slot,
            &WhereClause {
                id: Some(999),
                ..WhereClause::default()
            }
        )
        .is_err()
    );
}
