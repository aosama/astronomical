use std::collections::BTreeMap;

use serde_json::{Value, json};

use super::super::test_support::{
    ScriptedHubTransport, latest_revision_exchange,
    revision_metadata_exchange as metadata_exchange, sample_catalog_for_family,
};
use super::check_installed_catalog_models_for_updates;
use crate::library::discovered_model_test_support::discovered_chat_model;
use crate::library::model_updates::{ModelUpdateSource, ModelUpdateStore};
use crate::library::{DownloadCatalog, HuggingFaceHub};

const REPO_ID: &str = "astronomical-test/example-bonsai";
const CATALOG_REV: &str = "1111111111111111111111111111111111111111";
const NEWER_REV: &str = "2222222222222222222222222222222222222222";
const GIT_SHA1: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const UPDATED_GIT_SHA1: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn sample_catalog() -> DownloadCatalog {
    sample_catalog_for_family(REPO_ID, CATALOG_REV, "bonsai_ane")
}

fn valid_bonsai_manifest_bytes() -> Vec<u8> {
    serde_json::to_vec(&json!({
        "format_version": 1,
        "architecture": "bonsai_ane",
        "model_name": "example-bonsai",
        "context_slots": 131072,
        "output_head_file": "output_head.mlmodelc",
        "embed_tokens_file": "embed_tokens.bin",
        "chunks": [{"file_name": "chunk_00.mlmodelc", "layer_kinds": ["deltanet"]}]
    }))
    .expect("manifest bytes")
}

fn latest_exchange(revision: &str) -> (String, u16, Vec<u8>) {
    latest_revision_exchange(REPO_ID, revision)
}

fn revision_metadata_exchange(revision: &str) -> (String, u16, Vec<u8>) {
    metadata_exchange(REPO_ID, revision)
}

fn tree_exchange(revision: &str, entries: Value) -> (String, u16, Vec<u8>) {
    (
        format!("https://huggingface.co/api/models/{REPO_ID}/tree/{revision}?recursive=true"),
        200,
        serde_json::to_vec(&entries).unwrap(),
    )
}

fn bonsai_runtime_tree(manifest_oid: &str, extra_entries: &[Value]) -> Value {
    let mut entries = extra_entries.to_vec();
    entries.extend([
        json!({"type":"file","size":100,"path":"astronomical-ane-model.json","oid":manifest_oid}),
        json!({"type":"file","size":200,"path":"embed_tokens.bin","oid":GIT_SHA1}),
        json!({"type":"file","size":300,"path":"output_head.mlmodelc/model.mil","oid":GIT_SHA1}),
        json!({"type":"file","size":400,"path":"chunk_00.mlmodelc/model.mil","oid":GIT_SHA1}),
        json!({"type":"file","size":50,"path":"tokenizer.json","oid":GIT_SHA1}),
    ]);
    Value::Array(entries)
}

#[tokio::test]
async fn should_record_verified_remote_update_when_newer_hf_commit_passes_preflight() {
    let transport = ScriptedHubTransport::new([
        latest_exchange(NEWER_REV),
        revision_metadata_exchange(NEWER_REV),
        tree_exchange(NEWER_REV, bonsai_runtime_tree(UPDATED_GIT_SHA1, &[])),
        revision_metadata_exchange(CATALOG_REV),
        tree_exchange(CATALOG_REV, bonsai_runtime_tree(GIT_SHA1, &[])),
        (
            format!("https://huggingface.co/{REPO_ID}/raw/{NEWER_REV}/astronomical-ane-model.json"),
            200,
            valid_bonsai_manifest_bytes(),
        ),
    ]);
    let hub = HuggingFaceHub::new(transport);
    let store = ModelUpdateStore::in_memory();
    let catalog = sample_catalog();
    let installed = discovered_chat_model(
        "example-bonsai",
        Some(REPO_ID),
        CATALOG_REV,
        &format!("/managed/models/{REPO_ID}"),
    );

    let summary = check_installed_catalog_models_for_updates(
        &catalog,
        std::slice::from_ref(&installed),
        &hub,
        &store,
        1_234_567,
    )
    .await;

    assert_eq!(summary.checked_model_count, 1);
    assert_eq!(summary.verified_update_count, 1);
    assert_eq!(summary.failed_model_count, 0);
    assert_eq!(store.last_checked_at_unix_millis(), Some(1_234_567));

    let updates = store.available_updates(
        &catalog,
        &[installed],
        &BTreeMap::new(),
        Some(std::path::Path::new("/managed/models")),
        None,
    );
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].available_revision, NEWER_REV);
    assert_eq!(updates[0].source, ModelUpdateSource::HuggingFace);
    assert_eq!(updates[0].approximate_size_bytes, 1_050);
}

#[tokio::test]
async fn should_ignore_broken_or_unexecutable_newer_hf_commit_without_prompting() {
    let transport = ScriptedHubTransport::new([
        latest_exchange(NEWER_REV),
        revision_metadata_exchange(NEWER_REV),
        // Missing chunk_00.mlmodelc -> fails executable preflight.
        tree_exchange(
            NEWER_REV,
            json!([
                {"type":"file","size":100,"path":"astronomical-ane-model.json","oid":GIT_SHA1},
                {"type":"file","size":200,"path":"embed_tokens.bin","oid":GIT_SHA1},
                {"type":"file","size":300,"path":"output_head.mlmodelc/model.mil","oid":GIT_SHA1}
            ]),
        ),
        (
            format!("https://huggingface.co/api/models/{REPO_ID}/revision/{CATALOG_REV}"),
            404,
            b"{}".to_vec(),
        ),
        (
            format!("https://huggingface.co/{REPO_ID}/raw/{NEWER_REV}/astronomical-ane-model.json"),
            200,
            valid_bonsai_manifest_bytes(),
        ),
    ]);
    let hub = HuggingFaceHub::new(transport);
    let store = ModelUpdateStore::in_memory();
    let catalog = sample_catalog();
    let installed = discovered_chat_model(
        "example-bonsai",
        Some(REPO_ID),
        CATALOG_REV,
        &format!("/managed/models/{REPO_ID}"),
    );

    let summary = check_installed_catalog_models_for_updates(
        &catalog,
        std::slice::from_ref(&installed),
        &hub,
        &store,
        9_999,
    )
    .await;

    assert_eq!(summary.checked_model_count, 1);
    assert_eq!(summary.verified_update_count, 0);
    assert_eq!(summary.failed_model_count, 1);
    assert!(
        store
            .available_updates(
                &catalog,
                &[installed],
                &BTreeMap::new(),
                Some(std::path::Path::new("/managed/models")),
                None,
            )
            .is_empty(),
        "unexecutable remote commit must never be surfaced as a promptable update"
    );
}

#[tokio::test]
async fn should_ignore_hf_commit_that_only_changes_readme_or_images() {
    let transport = ScriptedHubTransport::new([
        latest_exchange(NEWER_REV),
        revision_metadata_exchange(NEWER_REV),
        tree_exchange(
            NEWER_REV,
            bonsai_runtime_tree(
                GIT_SHA1,
                &[
                    json!({"type":"file","size":1200,"path":"README.md","oid":UPDATED_GIT_SHA1}),
                    json!({"type":"file","size":8000,"path":"assets/screenshot.png","oid":UPDATED_GIT_SHA1}),
                ],
            ),
        ),
        revision_metadata_exchange(CATALOG_REV),
        tree_exchange(
            CATALOG_REV,
            bonsai_runtime_tree(
                GIT_SHA1,
                &[json!({"type":"file","size":500,"path":"README.md","oid":GIT_SHA1})],
            ),
        ),
    ]);
    let hub = HuggingFaceHub::new(transport);
    let store = ModelUpdateStore::in_memory();
    let catalog = sample_catalog();
    let installed = discovered_chat_model(
        "example-bonsai",
        Some(REPO_ID),
        CATALOG_REV,
        &format!("/managed/models/{REPO_ID}"),
    );

    let summary = check_installed_catalog_models_for_updates(
        &catalog,
        std::slice::from_ref(&installed),
        &hub,
        &store,
        10_000,
    )
    .await;

    assert_eq!(summary.checked_model_count, 1);
    assert_eq!(summary.verified_update_count, 0);
    assert_eq!(summary.failed_model_count, 0);
    assert!(
        store
            .available_updates(
                &catalog,
                &[installed],
                &BTreeMap::new(),
                Some(std::path::Path::new("/managed/models")),
                None,
            )
            .is_empty(),
        "README or screenshot edits must not prompt users to re-download model weights"
    );
}
