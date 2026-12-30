use std::fs;

use super::{
    BONSAI_ANE_MODEL_FAMILY, bundle_revision, discover_bonsai_ane_model,
    recognizes_bonsai_ane_directory,
};
use crate::families::bonsai_ane::manifest::sample_manifest_for_tests;

fn write_bundle_fixture(directory: &std::path::Path) {
    let manifest = sample_manifest_for_tests();
    manifest.write_to_directory(directory).unwrap();
    fs::write(directory.join("tokenizer.json"), b"{}").unwrap();
    fs::write(directory.join("embed_tokens.bin"), vec![0_u8; 64]).unwrap();
    fs::create_dir(directory.join("output_head.mlmodelc")).unwrap();
    fs::write(
        directory.join("output_head.mlmodelc").join("weights.bin"),
        vec![0_u8; 128],
    )
    .unwrap();
    fs::create_dir(directory.join("chunk_00.mlmodelc")).unwrap();
    fs::write(
        directory.join("chunk_00.mlmodelc").join("weights.bin"),
        vec![0_u8; 256],
    )
    .unwrap();
}

#[test]
fn should_discover_complete_bonsai_ane_bundle_and_measure_size() {
    let directory = tempfile::tempdir().unwrap();
    write_bundle_fixture(directory.path());
    assert!(recognizes_bonsai_ane_directory(directory.path()));
    let discovered = discover_bonsai_ane_model(directory.path(), "bonsai-ane-test").unwrap();
    assert_eq!(discovered.revision, bundle_revision(directory.path()));
    assert_eq!(discovered.model_family, BONSAI_ANE_MODEL_FAMILY);
    assert_eq!(discovered.model_size_bytes, 64 + 128 + 256);
    assert!(matches!(
        discovered.capabilities,
        crate::ModelCapabilities::Chat(ref chat)
            if chat.context_window == 8192
                && chat.max_input_tokens == 8191
                && chat.max_output_tokens == 8191
    ));
}

#[test]
fn should_ignore_incomplete_or_unmarked_directory() {
    let empty_dir = tempfile::tempdir().unwrap();
    assert!(!recognizes_bonsai_ane_directory(empty_dir.path()));
    assert!(discover_bonsai_ane_model(empty_dir.path(), "empty").is_none());

    let incomplete_dir = tempfile::tempdir().unwrap();
    write_bundle_fixture(incomplete_dir.path());
    fs::remove_dir_all(incomplete_dir.path().join("chunk_00.mlmodelc")).unwrap();
    assert!(discover_bonsai_ane_model(incomplete_dir.path(), "incomplete").is_none());
}

#[test]
fn should_discover_128k_tiered_bonsai_ane_bundle_capabilities() {
    let directory = tempfile::tempdir().unwrap();
    write_bundle_fixture(directory.path());
    let mut manifest = sample_manifest_for_tests();
    manifest.context_slots = 131_072;
    manifest.bank_slots = Some(8_192);
    manifest.context_tiers = vec![8_192, 16_384, 32_768, 65_536, 131_072];
    manifest.write_to_directory(directory.path()).unwrap();

    let discovered = discover_bonsai_ane_model(directory.path(), "bonsai-ane-128k").unwrap();
    assert!(matches!(
        discovered.capabilities,
        crate::ModelCapabilities::Chat(ref chat)
            if chat.context_window == 131_072
                && chat.max_input_tokens == 131_071
                && chat.max_output_tokens == 65_535
    ));
}

#[test]
fn should_require_and_count_optional_untied_lm_head_file_during_discovery() {
    let directory = tempfile::tempdir().unwrap();
    write_bundle_fixture(directory.path());
    let mut manifest = sample_manifest_for_tests();
    manifest.tied_output_head = false;
    manifest.lm_head_file = Some("lm_head.bin".to_owned());
    manifest.write_to_directory(directory.path()).unwrap();

    // Missing lm_head.bin causes discovery to skip the incomplete bundle.
    assert!(discover_bonsai_ane_model(directory.path(), "bonsai-9b-incomplete").is_none());

    fs::write(directory.path().join("lm_head.bin"), vec![0_u8; 512]).unwrap();
    let discovered = discover_bonsai_ane_model(directory.path(), "bonsai-9b").unwrap();
    assert_eq!(discovered.model_size_bytes, 64 + 128 + 256 + 512);
}
