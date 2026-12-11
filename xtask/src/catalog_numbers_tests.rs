//! Beside-source tests for `catalog-numbers`: the pure argument, Hub-listing,
//! and byte-arithmetic units, with the thin edges (curl, artifact validation)
//! left to the manual run the playbook records.

use std::path::PathBuf;

use super::{
    CatalogNumbersOptions, binary_gigabytes, draft_vocabulary_payload_bytes,
    output_head_payload_facts, parse_arguments, parse_repository_file_sizes,
    ranked_code_token_count, repository_download_size_bytes, shard_path_in_model_directory,
    ssd_resident_ngram_table_bytes, static_memory_base_bytes,
};

const VALID_REVISION: &str = "1818a053e7a73515b84be7661dd628c4db7e375f";

fn arguments_with(
    model_id_extras: &[&str],
    revision: Option<&str>,
    directory: Option<&str>,
) -> Vec<String> {
    let mut arguments = vec!["mlx-community/Example-9B".to_owned()];
    arguments.extend(model_id_extras.iter().map(|extra| (*extra).to_owned()));
    if let Some(revision) = revision {
        arguments.push("--revision".to_owned());
        arguments.push((*revision).to_owned());
    }
    if let Some(directory) = directory {
        arguments.push("--model-directory".to_owned());
        arguments.push((*directory).to_owned());
    }
    arguments
}

#[test]
fn should_parse_the_model_id_and_both_required_flags() {
    let options = parse_arguments(&arguments_with(
        &[],
        Some(VALID_REVISION),
        Some("/models/Example-9B"),
    ))
    .expect("a complete invocation should parse");

    assert_eq!(
        options,
        CatalogNumbersOptions {
            huggingface_id: "mlx-community/Example-9B".to_owned(),
            revision: VALID_REVISION.to_owned(),
            model_directory: PathBuf::from("/models/Example-9B"),
        }
    );
}

#[test]
fn should_refuse_an_invocation_missing_the_model_id_revision_or_directory() {
    // No model ID: flags alone are refused.
    assert!(
        parse_arguments(&[
            "--revision".to_owned(),
            VALID_REVISION.to_owned(),
            "--model-directory".to_owned(),
            "/models/Example-9B".to_owned()
        ])
        .is_err()
    );
    // A missing revision or directory is refused too.
    assert!(parse_arguments(&arguments_with(&[], None, Some("/models/Example-9B"))).is_err());
    assert!(parse_arguments(&arguments_with(&[], Some(VALID_REVISION), None)).is_err());
    // An empty invocation names the usage rather than guessing.
    assert!(parse_arguments(&[]).is_err());
}

#[test]
fn should_refuse_unknown_flags_duplicate_flags_and_a_second_model_id() {
    assert!(
        parse_arguments(&arguments_with(
            &["--unknown"],
            Some(VALID_REVISION),
            Some("/models/Example-9B")
        ))
        .is_err()
    );
    assert!(
        parse_arguments(&arguments_with(
            &["--revision", "abc"],
            Some(VALID_REVISION),
            Some("/models/Example-9B")
        ))
        .is_err()
    );
    assert!(
        parse_arguments(&arguments_with(
            &["other-org/Other-9B"],
            Some(VALID_REVISION),
            Some("/models/Example-9B")
        ))
        .is_err()
    );
}

#[test]
fn should_refuse_a_flag_given_without_its_value() {
    assert!(
        parse_arguments(&[
            "mlx-community/Example-9B".to_owned(),
            "--revision".to_owned()
        ])
        .is_err()
    );
    assert!(
        parse_arguments(&[
            "mlx-community/Example-9B".to_owned(),
            "--revision".to_owned(),
            VALID_REVISION.to_owned(),
            "--model-directory".to_owned()
        ])
        .is_err()
    );
}

#[test]
fn should_refuse_a_repeated_model_directory_instead_of_analyzing_the_last_one() {
    let repeated_directory_arguments = [
        "mlx-community/Example-9B".to_owned(),
        "--revision".to_owned(),
        VALID_REVISION.to_owned(),
        "--model-directory".to_owned(),
        "/models/Right-9B".to_owned(),
        "--model-directory".to_owned(),
        "/models/Wrong-9B".to_owned(),
    ];

    assert!(parse_arguments(&repeated_directory_arguments).is_err());
}

#[test]
fn should_refuse_identities_and_revisions_outside_the_catalog_rules() {
    // A single-component identity is not a Hub repository ID.
    assert!(
        parse_arguments(&[
            "Example-9B".to_owned(),
            "--revision".to_owned(),
            VALID_REVISION.to_owned(),
            "--model-directory".to_owned(),
            "/models/Example-9B".to_owned()
        ])
        .is_err()
    );
    // A moving ref is not an immutable revision.
    assert!(
        parse_arguments(&[
            "mlx-community/Example-9B".to_owned(),
            "--revision".to_owned(),
            "main".to_owned(),
            "--model-directory".to_owned(),
            "/models/Example-9B".to_owned()
        ])
        .is_err()
    );
}

#[test]
fn should_sum_the_file_sizes_the_hub_lists_for_the_pinned_revision() {
    let listing_json = serde_json::json!([
        {"type": "file", "path": "config.json", "size": 220_062_u64},
        {"type": "file", "path": "model-00001-of-00002.safetensors", "size": 5_000_000_000_u64},
        {"type": "file", "path": "model-00002-of-00002.safetensors", "size": 4_000_000_000_u64}
    ])
    .to_string();

    let repository_file_sizes =
        parse_repository_file_sizes(&listing_json).expect("a file listing should parse");

    assert_eq!(
        repository_file_sizes,
        [220_062_u64, 5_000_000_000, 4_000_000_000]
    );
    assert_eq!(
        repository_download_size_bytes(&repository_file_sizes).expect("the sum fits in 64 bits"),
        9_000_220_062
    );
}

#[test]
fn should_skip_subfolder_entries_because_they_carry_no_bytes_of_their_own() {
    let listing_json = serde_json::json!([
        {"type": "directory", "path": "tokenizer"},
        {"type": "file", "path": "tokenizer/tokenizer.json", "size": 1_000_u64},
        {"type": "file", "path": "config.json", "size": 220_u64}
    ])
    .to_string();

    let repository_file_sizes = parse_repository_file_sizes(&listing_json)
        .expect("a listing with a subfolder should parse");

    assert_eq!(repository_file_sizes, [1_000_u64, 220]);
}

#[test]
fn should_refuse_a_hub_listing_that_is_an_error_object_not_json_empty_or_sizeless() {
    assert!(parse_repository_file_sizes(r#"{"error": "Not Found"}"#).is_err());
    assert!(parse_repository_file_sizes("not json at all").is_err());
    assert!(
        parse_repository_file_sizes("[]").is_err(),
        "an empty listing is a revision that published nothing, not a zero-byte download"
    );
    assert!(
        parse_repository_file_sizes(r#"[{"type": "file", "path": "config.json", "size": null}]"#)
            .is_err(),
        "a sizeless file record must not read as zero bytes"
    );
    assert!(
        parse_repository_file_sizes(r#"[{"path": "config.json"}]"#).is_err(),
        "an entry with neither a directory type nor a size must not read as zero bytes"
    );
}

#[test]
fn should_refuse_a_repository_whose_file_sizes_overflow_a_64_bit_total() {
    assert!(repository_download_size_bytes(&[u64::MAX, 1]).is_err());
    assert_eq!(
        repository_download_size_bytes(&[u64::MAX - 1, 1]).expect("the total is exactly u64::MAX"),
        u64::MAX
    );
}

#[test]
fn should_refuse_a_shard_name_that_leaves_the_model_folder() {
    let model_directory = std::path::Path::new("/models/Example-9B");

    assert!(shard_path_in_model_directory(model_directory, "../secret.safetensors").is_err());
    assert!(shard_path_in_model_directory(model_directory, "/etc/passwd").is_err());
    assert!(shard_path_in_model_directory(model_directory, "nested/shard.safetensors").is_err());
    assert!(shard_path_in_model_directory(model_directory, "").is_err());
    assert_eq!(
        shard_path_in_model_directory(model_directory, "model-00001-of-00002.safetensors")
            .expect("a plain file name inside the folder is accepted"),
        PathBuf::from("/models/Example-9B/model-00001-of-00002.safetensors")
    );
}

#[test]
fn should_compose_the_static_memory_base_from_resident_vision_and_auxiliary_payloads() {
    assert_eq!(
        static_memory_base_bytes(20_000_000_000, 893_142_496, 510_062_208),
        21_403_204_704
    );
    // A text-only artifact still composes: its vision and auxiliary payloads
    // are zero, not an error.
    assert_eq!(static_memory_base_bytes(8_000_000_000, 0, 0), 8_000_000_000);
}

#[test]
fn should_name_the_ssd_resident_ngram_table_as_the_target_payload_beside_resident() {
    assert_eq!(
        ssd_resident_ngram_table_bytes(22_414_733_946, 9_614_447_226).expect("the split is valid"),
        12_800_286_720
    );
    // An artifact whose resident payload exceeds its target payload is a
    // broken reading, refused rather than wrapped.
    assert!(ssd_resident_ngram_table_bytes(100, 101).is_err());
}

#[test]
fn should_report_memory_in_binary_gigabytes() {
    assert!((binary_gigabytes(1_073_741_824) - 1.0).abs() < f64::EPSILON);
    assert!((binary_gigabytes(35_221_034_290) - 32.80).abs() < 0.01);
    assert_eq!(binary_gigabytes(0), 0.0);
}

#[test]
fn should_share_the_output_head_across_the_ranked_rows_exactly() {
    // The oQ4e output head: 248,320 rows at 1,664 bytes each, 32,768 of them
    // gathered for drafting.
    assert_eq!(
        draft_vocabulary_payload_bytes(32_768, 413_204_480, 248_320)
            .expect("the head divides evenly"),
        54_525_952
    );
    assert_eq!(
        draft_vocabulary_payload_bytes(0, 413_204_480, 248_320).expect("zero rows"),
        0
    );
    assert!(draft_vocabulary_payload_bytes(32_768, 413_204_481, 248_320).is_err());
    assert!(draft_vocabulary_payload_bytes(32_768, 413_204_480, 0).is_err());
}

#[test]
fn should_count_the_ranked_tokens_the_registry_lists() {
    let registry_directory = tempfile::tempdir().expect("a temporary directory");
    let registry_file = registry_directory.path().join("code_tokens.json");
    std::fs::write(
        &registry_file,
        r#"{"corpus_token_count": 10, "ranked_tokens": ["a", "b", "c"]}"#,
    )
    .expect("the fixture should write");

    assert_eq!(
        ranked_code_token_count(&registry_file).expect("the registry should parse"),
        3
    );
    std::fs::write(&registry_file, r#"{"description": "no ranked tokens"}"#)
        .expect("the fixture should write");
    assert!(ranked_code_token_count(&registry_file).is_err());
    assert!(ranked_code_token_count(&registry_directory.path().join("missing.json")).is_err());
}

#[test]
fn should_read_the_output_head_facts_from_the_index_and_the_shared_header_parser() {
    let fixture_directory = tempfile::tempdir().expect("a temporary directory");
    std::fs::write(
        fixture_directory
            .path()
            .join("model.safetensors.index.json"),
        r#"{"weight_map": {"language_model.lm_head.weight": "model-00001-of-00001.safetensors"}}"#,
    )
    .expect("the fixture should write");

    // A two-row U32 head: the declared byte range must match shape × dtype,
    // exactly as a real shard's does.
    let header_json = br#"{"language_model.lm_head.weight": {"dtype": "U32", "shape": [2, 4], "data_offsets": [0, 32]}}"#
        .to_vec();
    let mut shard_file_bytes = (header_json.len() as u64).to_le_bytes().to_vec();
    shard_file_bytes.extend_from_slice(&header_json);
    shard_file_bytes.extend_from_slice(&[0_u8; 32]);
    std::fs::write(
        fixture_directory
            .path()
            .join("model-00001-of-00001.safetensors"),
        shard_file_bytes,
    )
    .expect("the fixture should write");

    let (lm_head_payload_bytes, lm_head_row_count) =
        output_head_payload_facts(fixture_directory.path()).expect("the head facts should read");

    assert_eq!(lm_head_payload_bytes, 32);
    assert_eq!(lm_head_row_count, 2);
    assert_eq!(
        draft_vocabulary_payload_bytes(5, lm_head_payload_bytes, lm_head_row_count)
            .expect("the head divides evenly"),
        80
    );
}

#[test]
fn should_count_the_output_heads_scales_and_biases_when_they_sit_in_another_shard() {
    let fixture_directory = tempfile::tempdir().expect("a temporary directory");
    std::fs::write(
        fixture_directory
            .path()
            .join("model.safetensors.index.json"),
        r#"{"weight_map": {
            "language_model.lm_head.weight": "model-00001-of-00002.safetensors",
            "language_model.lm_head.scales": "model-00002-of-00002.safetensors",
            "language_model.lm_head.biases": "model-00002-of-00002.safetensors"
        }}"#,
    )
    .expect("the fixture should write");

    // The weight is 32 bytes in the first shard; the scales and biases are two
    // BF16 rows of 2 bytes each in the second shard. Counting only the weight's
    // shard would report 32 bytes and undercount the head by 8.
    let weight_header = br#"{"language_model.lm_head.weight": {"dtype": "U32", "shape": [2, 4], "data_offsets": [0, 32]}}"#;
    let scales_and_biases_header = br#"{"language_model.lm_head.scales": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [0, 4]}, "language_model.lm_head.biases": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [4, 8]}}"#;
    write_safetensors_shard(
        &fixture_directory
            .path()
            .join("model-00001-of-00002.safetensors"),
        weight_header,
        32,
    );
    write_safetensors_shard(
        &fixture_directory
            .path()
            .join("model-00002-of-00002.safetensors"),
        scales_and_biases_header,
        8,
    );

    let (lm_head_payload_bytes, lm_head_row_count) =
        output_head_payload_facts(fixture_directory.path()).expect("the head facts should read");

    assert_eq!(lm_head_payload_bytes, 40);
    assert_eq!(lm_head_row_count, 2);
}

/// Writes a safetensors file: the length-prefixed header, then `payload_byte_count`
/// zero bytes, so the declared offsets match a real shard's layout.
fn write_safetensors_shard(
    shard_path: &std::path::Path,
    header_json: &[u8],
    payload_byte_count: usize,
) {
    let mut shard_file_bytes = (header_json.len() as u64).to_le_bytes().to_vec();
    shard_file_bytes.extend_from_slice(header_json);
    shard_file_bytes.extend(std::iter::repeat_n(0_u8, payload_byte_count));
    std::fs::write(shard_path, shard_file_bytes).expect("the shard fixture should write");
}

#[test]
fn should_refuse_an_output_head_the_index_does_not_name() {
    let fixture_directory = tempfile::tempdir().expect("a temporary directory");
    std::fs::write(
        fixture_directory
            .path()
            .join("model.safetensors.index.json"),
        r#"{"weight_map": {}}"#,
    )
    .expect("the fixture should write");

    assert!(output_head_payload_facts(fixture_directory.path()).is_err());
}
