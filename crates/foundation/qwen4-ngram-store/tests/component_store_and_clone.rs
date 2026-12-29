//! Component tests for SafeTensors positional row I/O, SHA-256 catalog backups,
//! explicit user-named customized N-gram model creation, and read-only base protection.

use std::fs;
use std::path::Path;

use ngram_database_contract::{FactInputShape, WhereClause};
use qwen4_ngram_store::catalog::{NgramCatalogStore, sha256_of_row_bytes};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::disk_inspector::{
    DiskDeleteOutcome, Qwen4DiskNgramInspector, try_delete_facts_on_disk,
};
use qwen4_ngram_store::ngram_geometry::Qwen4NgramGeometry;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;
use qwen4_ngram_store::safetensors_index::SafetensorsShardMap;
use qwen4_ngram_store::writable_clone::{WritableCloneSlot, create_custom_ngram_model};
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
    fs::write(
        directory.join(".astronomical-library-provenance.json"),
        r#"{"huggingface_id":"org/qwen4-test"}"#,
    )
    .expect("write simulated library provenance");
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

fn setup_base_checkpoint_in_temp() -> (
    tempfile::TempDir,
    std::path::PathBuf,
    std::path::PathBuf,
    Qwen4CheckpointConfig,
) {
    let temp = tempdir().expect("tempdir");
    let models_dir = temp.path().join("models");
    let base_dir = models_dir.join("org").join("qwen4-test");
    fs::create_dir_all(&base_dir).expect("create base dir");
    let base_config = write_synthetic_qwen4_checkpoint(&base_dir);
    (temp, models_dir, base_dir, base_config)
}

#[test]
fn should_create_distinct_custom_model_strip_upstream_provenance_and_keep_base_untouched() {
    let (_temp, models_dir, base_dir, base_config) = setup_base_checkpoint_in_temp();
    let base_safetensors_before = fs::read(base_dir.join("model.safetensors")).expect("read base");

    // Base checkpoint is read-only and refuses mutations directly.
    let base_slot = WritableCloneSlot::inspect_model("qwen4-test", &base_dir);
    assert!(!base_slot.is_custom_ngram_model);
    assert!(base_slot.require_writable_custom_model().is_err());
    assert!(Qwen4DiskNgramInspector::open_writable_existing_clone(base_slot.clone()).is_err());

    // Create explicit user-named custom N-gram model under <models_dir>/local/qwen4-test-custom.
    let custom_slot =
        create_custom_ngram_model(&models_dir, "qwen4-test", &base_dir, "qwen4-test-custom")
            .expect("create custom model");
    assert!(custom_slot.is_custom_ngram_model);
    assert_eq!(custom_slot.model_id, "qwen4-test-custom");
    assert_eq!(custom_slot.base_model_id.as_deref(), Some("qwen4-test"));
    assert_eq!(
        custom_slot.checkpoint_directory.file_name().unwrap(),
        "qwen4-test-custom"
    );
    assert!(
        !custom_slot
            .checkpoint_directory
            .join(".astronomical-library-provenance.json")
            .exists(),
        "upstream library provenance must be stripped so catalog updates never overwrite custom facts"
    );

    let fact_id = mutate_row_42_in_custom_model(&custom_slot, &base_config);
    let base_safetensors_after =
        fs::read(base_dir.join("model.safetensors")).expect("re-read base");
    assert_eq!(base_safetensors_before, base_safetensors_after);

    let post_inspector = Qwen4DiskNgramInspector::open_readonly(custom_slot.clone()).expect("open");
    let selected = post_inspector
        .select_verified_facts(&WhereClause::default())
        .expect("select facts");
    assert_eq!(selected.len(), 1);
    assert!(selected[0].all_disk_rows_intact);

    let delete_outcome = try_delete_facts_on_disk(
        &custom_slot,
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
    let custom_restored =
        fs::read(custom_slot.checkpoint_directory.join("model.safetensors")).expect("read custom");
    assert_eq!(base_safetensors_before, custom_restored);
}

fn mutate_row_42_in_custom_model(
    slot: &WritableCloneSlot,
    base_config: &Qwen4CheckpointConfig,
) -> u64 {
    write_custom_row_fact(slot, base_config, 42, "Project Zephyr", 0.03)
}

fn write_custom_row_fact(
    slot: &WritableCloneSlot,
    base_config: &Qwen4CheckpointConfig,
    row_id: u64,
    phrase: &str,
    slope: f32,
) -> u64 {
    let clone_map = SafetensorsShardMap::open(&slot.checkpoint_directory).expect("open shard map");
    let clone_store =
        NgramShardFileStore::open(base_config, &clone_map, true).expect("open writable store");
    let original_bytes = clone_store.read_raw_head_row(row_id).expect("read row");
    let mut catalog = NgramCatalogStore::load_or_empty(&slot.catalog_path).expect("load catalog");
    let pre_sha = catalog.ensure_original_backup(row_id, original_bytes);
    let custom_values: Vec<f32> = (0..128).map(|idx| (idx as f32 - 64.0) * slope).collect();
    let written_bytes = clone_store
        .quantize_and_write_head_row(row_id, &custom_values)
        .expect("write row");
    clone_store.sync_all().expect("sync clone");
    let inspected_after = clone_store.inspect_head_row(row_id).expect("inspect row");
    let fact_id = catalog.allocate_id();
    let mut entry = qwen4_ngram_store::test_support::build_sample_locked_fact(
        fact_id,
        row_id,
        pre_sha,
        sha256_of_row_bytes(&written_bytes),
    );
    entry.fact = FactInputShape::PhraseFact {
        phrase: phrase.to_owned(),
        fact_text: "Port 9471 in Zurich".to_owned(),
    };
    entry.revision = 2;
    entry.touched_rows[0].shard_index = inspected_after.coordinate.shard_index;
    entry.touched_rows[0].shard_local_row = inspected_after.coordinate.shard_local_row;
    entry.touched_rows[0].shard_file_name = inspected_after.shard_file_name;
    entry.touched_rows[0].weight_file_offset = inspected_after.weight_file_offset;
    catalog.facts.push(entry);
    catalog
        .save_atomic(&slot.catalog_path)
        .expect("save catalog");
    fact_id
}

#[test]
fn should_reject_invalid_custom_names_duplicate_names_and_out_of_bounds_rows() {
    let (_temp, models_dir, base_dir, _) = setup_base_checkpoint_in_temp();

    for invalid_name in [
        "",
        "   ",
        "../escape",
        ".hidden",
        "-dash",
        "qwen4-test",
        "bad/name",
    ] {
        assert!(
            create_custom_ngram_model(&models_dir, "qwen4-test", &base_dir, invalid_name).is_err(),
            "should reject `{invalid_name}`"
        );
    }
    let created = create_custom_ngram_model(&models_dir, "qwen4-test", &base_dir, "qwen4-work")
        .expect("first create");
    assert!(
        create_custom_ngram_model(&models_dir, "qwen4-test", &base_dir, "qwen4-work").is_err(),
        "duplicate custom model name must be rejected"
    );

    let inspector = Qwen4DiskNgramInspector::open_readonly(created.clone()).expect("open");
    let past_end = inspector.overview(false).total_padded_rows;
    assert!(inspector.inspect_raw_row(past_end).is_err());
    assert!(
        try_delete_facts_on_disk(
            &created,
            &WhereClause {
                id: Some(999),
                ..WhereClause::default()
            }
        )
        .is_err()
    );
}

#[test]
fn should_attribute_cross_entity_row_collisions_and_require_gpu_recompile_on_shared_row_delete() {
    let (_temp, models_dir, base_dir, base_config) = setup_base_checkpoint_in_temp();
    let custom_slot =
        create_custom_ngram_model(&models_dir, "qwen4-test", &base_dir, "qwen4-collision")
            .expect("create custom model");

    let first_id = write_custom_row_fact(&custom_slot, &base_config, 42, "Project Zephyr", 0.03);
    let second_id = write_custom_row_fact(
        &custom_slot,
        &base_config,
        42,
        "Different Entity Sharing Suffix",
        -0.05,
    );

    let inspector = Qwen4DiskNgramInspector::open_readonly(custom_slot.clone()).expect("open");
    let verified = inspector
        .select_verified_facts(&WhereClause::default())
        .expect("select verified");
    assert_eq!(verified.len(), 2);
    assert!(!verified[0].all_disk_rows_intact);
    assert_eq!(verified[0].overwritten_row_count, 1);
    assert_eq!(verified[0].colliding_fact_ids, vec![second_id]);
    assert!(verified[1].all_disk_rows_intact);
    assert_eq!(verified[1].overwritten_row_count, 0);
    assert_eq!(verified[1].colliding_fact_ids, vec![first_id]);

    // Deleting the second fact on disk MUST refuse zero-GPU deletion and require GPU recompile
    // so surviving fact #1 never keeps deleted fact #2's weights on disk.
    let delete_second = try_delete_facts_on_disk(
        &custom_slot,
        &WhereClause {
            id: Some(second_id),
            ..WhereClause::default()
        },
    )
    .expect("attempt disk delete");
    assert_eq!(delete_second, DiskDeleteOutcome::RequiresGpuRecompile);
    let unchanged_catalog =
        NgramCatalogStore::load_or_empty(&custom_slot.catalog_path).expect("reload catalog");
    assert_eq!(unchanged_catalog.facts.len(), 2);
}
