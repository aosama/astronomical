//! Beside-source tests for `catalog-numbers`: the pure argument, Hub-listing,
//! and byte-arithmetic units, with the thin edges (curl, artifact validation)
//! left to the manual run the playbook records.

use std::path::{Path, PathBuf};

use super::{
    CatalogNumbersOptions, binary_gigabytes, draft_vocabulary_payload_bytes,
    output_head_payload_facts, parse_arguments, parse_repository_file_sizes,
    ranked_code_token_count, repository_download_size_bytes, shard_path_in_model_directory,
    ssd_resident_ngram_table_bytes, static_memory_base_bytes,
};

const VALID_REVISION: &str = "1818a053e7a73515b84be7661dd628c4db7e375f";

fn cli_arguments(command_line: &str) -> Vec<String> {
    command_line.split_whitespace().map(str::to_owned).collect()
}

/// Writes a safetensors file with a length-prefixed JSON header followed by zeroed payload bytes.
fn write_safetensors_shard(shard_path: &Path, header_json: &[u8], payload_byte_count: usize) {
    let mut shard_file_bytes = (header_json.len() as u64).to_le_bytes().to_vec();
    shard_file_bytes.extend_from_slice(header_json);
    shard_file_bytes.extend(std::iter::repeat_n(0_u8, payload_byte_count));
    std::fs::write(shard_path, shard_file_bytes).expect("the shard fixture should write");
}

#[test]
fn should_parse_complete_cli_arguments_and_reject_missing_duplicate_or_invalid_flags() {
    let valid_command = format!(
        "mlx-community/Example-9B --revision {VALID_REVISION} --model-directory /models/Example-9B"
    );
    assert_eq!(
        parse_arguments(&cli_arguments(&valid_command)).expect("complete invocation should parse"),
        CatalogNumbersOptions {
            huggingface_id: "mlx-community/Example-9B".to_owned(),
            revision: VALID_REVISION.to_owned(),
            model_directory: PathBuf::from("/models/Example-9B"),
        }
    );

    for rejected_command in [
        String::new(),
        format!("--revision {VALID_REVISION} --model-directory /models/Example-9B"),
        "mlx-community/Example-9B --model-directory /models/Example-9B".to_owned(),
        format!("mlx-community/Example-9B --revision {VALID_REVISION}"),
        "mlx-community/Example-9B --revision".to_owned(),
        format!("mlx-community/Example-9B --revision {VALID_REVISION} --model-directory"),
        format!(
            "mlx-community/Example-9B --unknown --revision {VALID_REVISION} --model-directory /models/Example-9B"
        ),
        format!(
            "mlx-community/Example-9B --revision abc --revision {VALID_REVISION} --model-directory /models/Example-9B"
        ),
        format!(
            "mlx-community/Example-9B --revision {VALID_REVISION} --model-directory /models/Right-9B --model-directory /models/Wrong-9B"
        ),
        format!(
            "mlx-community/Example-9B other-org/Other-9B --revision {VALID_REVISION} --model-directory /models/Example-9B"
        ),
        format!("Example-9B --revision {VALID_REVISION} --model-directory /models/Example-9B"),
        "mlx-community/Example-9B --revision main --model-directory /models/Example-9B".to_owned(),
    ] {
        assert!(
            parse_arguments(&cli_arguments(&rejected_command)).is_err(),
            "{rejected_command:?} must fail closed"
        );
    }
}

#[test]
fn should_parse_hub_file_listings_and_enforce_download_size_and_shard_path_bounds() {
    let listing_json = serde_json::json!([
        {"type": "directory", "path": "tokenizer"},
        {"type": "file", "path": "config.json", "size": 220_062_u64},
        {"type": "file", "path": "model-00001-of-00002.safetensors", "size": 5_000_000_000_u64},
        {"type": "file", "path": "model-00002-of-00002.safetensors", "size": 4_000_000_000_u64}
    ])
    .to_string();
    let file_sizes = parse_repository_file_sizes(&listing_json).expect("file listing should parse");
    assert_eq!(file_sizes, [220_062_u64, 5_000_000_000, 4_000_000_000]);
    assert_eq!(
        repository_download_size_bytes(&file_sizes).expect("sum fits in u64"),
        9_000_220_062
    );
    assert_eq!(
        repository_download_size_bytes(&[u64::MAX - 1, 1]).expect("exact u64::MAX fits"),
        u64::MAX
    );
    assert!(repository_download_size_bytes(&[u64::MAX, 1]).is_err());

    for invalid_listing in [
        r#"{"error": "Not Found"}"#,
        "not json at all",
        "[]",
        r#"[{"type": "file", "path": "config.json", "size": null}]"#,
        r#"[{"path": "config.json"}]"#,
    ] {
        assert!(parse_repository_file_sizes(invalid_listing).is_err());
    }

    let model_directory = Path::new("/models/Example-9B");
    assert_eq!(
        shard_path_in_model_directory(model_directory, "model-00001-of-00002.safetensors")
            .expect("plain shard filename is accepted"),
        PathBuf::from("/models/Example-9B/model-00001-of-00002.safetensors")
    );
    for unsafe_shard_name in [
        "../secret.safetensors",
        "/etc/passwd",
        "nested/shard.safetensors",
        "",
    ] {
        assert!(shard_path_in_model_directory(model_directory, unsafe_shard_name).is_err());
    }
}

#[test]
fn should_compute_memory_bases_ngram_splits_binary_gigabytes_and_draft_vocabulary_bytes() {
    assert_eq!(
        static_memory_base_bytes(20_000_000_000, 893_142_496, 510_062_208),
        21_403_204_704
    );
    assert_eq!(static_memory_base_bytes(8_000_000_000, 0, 0), 8_000_000_000);

    assert_eq!(
        ssd_resident_ngram_table_bytes(22_414_733_946, 9_614_447_226).expect("valid split"),
        12_800_286_720
    );
    assert!(ssd_resident_ngram_table_bytes(100, 101).is_err());

    assert!((binary_gigabytes(1_073_741_824) - 1.0).abs() < f64::EPSILON);
    assert!((binary_gigabytes(35_221_034_290) - 32.80).abs() < 0.01);
    assert_eq!(binary_gigabytes(0), 0.0);

    assert_eq!(
        draft_vocabulary_payload_bytes(32_768, 413_204_480, 248_320)
            .expect("oQ4e output head divides evenly"),
        54_525_952
    );
    assert_eq!(
        draft_vocabulary_payload_bytes(0, 413_204_480, 248_320).expect("zero draft rows"),
        0
    );
    assert!(draft_vocabulary_payload_bytes(32_768, 413_204_481, 248_320).is_err());
    assert!(draft_vocabulary_payload_bytes(32_768, 413_204_480, 0).is_err());
}

#[test]
fn should_count_ranked_tokens_and_reject_malformed_or_missing_registries() {
    let registry_directory = tempfile::tempdir().expect("temporary registry directory");
    let registry_file = registry_directory.path().join("code_tokens.json");
    std::fs::write(
        &registry_file,
        r#"{"corpus_token_count": 10, "ranked_tokens": ["a", "b", "c"]}"#,
    )
    .expect("registry fixture writes");
    assert_eq!(
        ranked_code_token_count(&registry_file).expect("registry should parse"),
        3
    );

    std::fs::write(&registry_file, r#"{"description": "no ranked tokens"}"#)
        .expect("malformed registry fixture writes");
    assert!(ranked_code_token_count(&registry_file).is_err());
    assert!(ranked_code_token_count(&registry_directory.path().join("missing.json")).is_err());
}

#[test]
fn should_read_single_or_multi_shard_output_head_facts_and_reject_unindexed_heads() {
    let single_shard_dir = tempfile::tempdir().expect("single-shard fixture directory");
    std::fs::write(
        single_shard_dir.path().join("model.safetensors.index.json"),
        r#"{"weight_map": {"language_model.lm_head.weight": "model-00001-of-00001.safetensors"}}"#,
    )
    .expect("index writes");
    let weight_header =
        br#"{"language_model.lm_head.weight": {"dtype": "U32", "shape": [2, 4], "data_offsets": [0, 32]}}"#;
    write_safetensors_shard(
        &single_shard_dir
            .path()
            .join("model-00001-of-00001.safetensors"),
        weight_header,
        32,
    );
    assert_eq!(
        output_head_payload_facts(single_shard_dir.path()).expect("single-shard head reads"),
        (32, 2)
    );

    let split_shard_dir = tempfile::tempdir().expect("split-shard fixture directory");
    std::fs::write(
        split_shard_dir.path().join("model.safetensors.index.json"),
        r#"{"weight_map": {
            "language_model.lm_head.weight": "model-00001-of-00002.safetensors",
            "language_model.lm_head.scales": "model-00002-of-00002.safetensors",
            "language_model.lm_head.biases": "model-00002-of-00002.safetensors"
        }}"#,
    )
    .expect("split index writes");
    let companion_header = br#"{"language_model.lm_head.scales": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [0, 4]}, "language_model.lm_head.biases": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [4, 8]}}"#;
    write_safetensors_shard(
        &split_shard_dir
            .path()
            .join("model-00001-of-00002.safetensors"),
        weight_header,
        32,
    );
    write_safetensors_shard(
        &split_shard_dir
            .path()
            .join("model-00002-of-00002.safetensors"),
        companion_header,
        8,
    );
    assert_eq!(
        output_head_payload_facts(split_shard_dir.path()).expect("split-shard head reads"),
        (40, 2)
    );

    let empty_index_dir = tempfile::tempdir().expect("empty-index fixture directory");
    std::fs::write(
        empty_index_dir.path().join("model.safetensors.index.json"),
        r#"{"weight_map": {}}"#,
    )
    .expect("empty index writes");
    assert!(output_head_payload_facts(empty_index_dir.path()).is_err());
}
