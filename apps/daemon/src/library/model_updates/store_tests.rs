use std::collections::BTreeMap;
use std::path::Path;

use tempfile::TempDir;

use super::super::reminder_store::MODEL_UPDATE_REMINDER_COOLDOWN_MILLIS;
use super::{ModelUpdateSource, ModelUpdateStore, VerifiedRemoteRevision};
use crate::library::DownloadCatalog;
use crate::library::discovered_model_test_support::discovered_chat_model;

const REPO_ID: &str = "astronomical-test/example-qwen";
const CATALOG_REV: &str = "1111111111111111111111111111111111111111";
const OLDER_REV: &str = "0000000000000000000000000000000000000000";
const REMOTE_REV: &str = "2222222222222222222222222222222222222222";
const UNVERIFIED_REV: &str = "9999999999999999999999999999999999999999";

fn sample_catalog() -> DownloadCatalog {
    DownloadCatalog::parse_json(&format!(
        r#"{{"schema_version":7,"entries":[{{"huggingface_id":"{REPO_ID}","revision":"{CATALOG_REV}","family":"qwen3_5","approximate_memory_bytes":2000,"role":"chat","approximate_size_bytes":1000,"public":true}}]}}"#
    ))
    .expect("sample catalog should parse")
}

#[test]
fn should_detect_catalog_and_verified_remote_updates_for_managed_installations() {
    let temp = TempDir::new().expect("temp dir should create");
    let models_dir = temp.path().join("models");
    let installed_dir = models_dir.join(REPO_ID);
    let installed = discovered_chat_model(
        "example-qwen",
        Some(REPO_ID),
        OLDER_REV,
        &installed_dir.to_string_lossy(),
    );
    let catalog = sample_catalog();
    let store = ModelUpdateStore::in_state_directory(&temp.path().join("state"));

    let catalog_updates = store.available_updates_at(
        &catalog,
        std::slice::from_ref(&installed),
        &BTreeMap::new(),
        Some(&models_dir),
        None,
        1_000,
    );
    assert_eq!(catalog_updates.len(), 1);
    assert_eq!(catalog_updates[0].available_revision, CATALOG_REV);
    assert_eq!(catalog_updates[0].source, ModelUpdateSource::Catalog);
    assert!(catalog_updates[0].replaces_existing_in_place);
    assert_eq!(catalog_updates[0].reminder_deferred_until_unix_millis, None);

    store.record_verified_remote_revision(
        REPO_ID,
        VerifiedRemoteRevision {
            revision: REMOTE_REV.to_owned(),
            total_bytes: 2_500,
            last_modified: Some("2026-12-20T00:00:00Z".to_owned()),
            checked_at_unix_millis: 100,
        },
    );
    let remote_updates = store.available_updates_at(
        &catalog,
        &[installed],
        &BTreeMap::new(),
        Some(&models_dir),
        None,
        1_000,
    );
    assert_eq!(remote_updates.len(), 1);
    assert_eq!(remote_updates[0].available_revision, REMOTE_REV);
    assert_eq!(remote_updates[0].source, ModelUpdateSource::HuggingFace);
    assert_eq!(remote_updates[0].approximate_size_bytes, 2_500);
}

#[test]
fn should_report_shared_or_external_immutable_copy_and_clear_once_updated_copy_is_installed() {
    let catalog = sample_catalog();
    let store = ModelUpdateStore::in_memory();
    let managed_models_dir = Path::new("/managed/models");

    let shared_copy = discovered_chat_model(
        "example-qwen",
        Some(REPO_ID),
        OLDER_REV,
        "/shared/models/astronomical-test/example-qwen",
    );
    let updates = store.available_updates_at(
        &catalog,
        std::slice::from_ref(&shared_copy),
        &BTreeMap::new(),
        Some(managed_models_dir),
        None,
        1_000,
    );
    assert_eq!(updates.len(), 1);
    assert!(!updates[0].replaces_existing_in_place);

    // Once the newer copy is downloaded into managed models, the older shared copy stops prompting.
    let updated_managed_copy = discovered_chat_model(
        "example-qwen",
        Some(REPO_ID),
        CATALOG_REV,
        "/managed/models/astronomical-test/example-qwen",
    );
    let after_download = store.available_updates_at(
        &catalog,
        &[updated_managed_copy, shared_copy],
        &BTreeMap::new(),
        Some(managed_models_dir),
        None,
        1_000,
    );
    assert!(after_download.is_empty());

    // External hand-copied folder with a non-immutable config hash -> no false positive.
    let manual_external = discovered_chat_model(
        "example-qwen",
        None,
        "not-a-40-char-commit-sha",
        "/custom/astronomical-test/example-qwen",
    );
    let external_updates = store.available_updates_at(
        &catalog,
        &[manual_external],
        &BTreeMap::new(),
        Some(managed_models_dir),
        None,
        1_000,
    );
    assert!(external_updates.is_empty());
}

#[test]
fn should_snooze_on_not_now_and_remind_again_after_cooldown_or_newer_revision() {
    let temp = TempDir::new().expect("temp dir should create");
    let models_dir = temp.path().join("models");
    let installed_dir = models_dir.join(REPO_ID);
    let installed = discovered_chat_model(
        "example-qwen",
        Some(REPO_ID),
        OLDER_REV,
        &installed_dir.to_string_lossy(),
    );
    let catalog = sample_catalog();
    let store = ModelUpdateStore::in_state_directory(&temp.path().join("state"));

    let deferred_at = 1_000_000;
    let remind_after = store
        .defer_revision_at(REPO_ID, CATALOG_REV, deferred_at)
        .expect("deferral should persist");
    assert_eq!(
        remind_after,
        deferred_at + MODEL_UPDATE_REMINDER_COOLDOWN_MILLIS
    );

    // During the cooldown window, the deferral deadline is reported.
    let during_cooldown = store.available_updates_at(
        &catalog,
        std::slice::from_ref(&installed),
        &BTreeMap::new(),
        Some(&models_dir),
        None,
        deferred_at + 60_000,
    );
    assert_eq!(during_cooldown.len(), 1);
    assert_eq!(
        during_cooldown[0].reminder_deferred_until_unix_millis,
        Some(remind_after)
    );

    // Once the cooldown elapses, the reminder becomes active again automatically.
    let after_cooldown = store.available_updates_at(
        &catalog,
        std::slice::from_ref(&installed),
        &BTreeMap::new(),
        Some(&models_dir),
        None,
        remind_after,
    );
    assert_eq!(after_cooldown.len(), 1);
    assert_eq!(after_cooldown[0].reminder_deferred_until_unix_millis, None);

    // Deferring again pushes the reminder forward again; a newer remote commit supersedes immediately.
    let second_remind_after = store
        .defer_revision_at(REPO_ID, CATALOG_REV, remind_after)
        .expect("second deferral should persist");
    assert_eq!(
        second_remind_after,
        remind_after + MODEL_UPDATE_REMINDER_COOLDOWN_MILLIS
    );
    store.record_verified_remote_revision(
        REPO_ID,
        VerifiedRemoteRevision {
            revision: REMOTE_REV.to_owned(),
            total_bytes: 1_500,
            last_modified: None,
            checked_at_unix_millis: remind_after + 1,
        },
    );
    let newer_updates = store.available_updates_at(
        &catalog,
        std::slice::from_ref(&installed),
        &BTreeMap::new(),
        Some(&models_dir),
        None,
        remind_after + 1,
    );
    assert_eq!(newer_updates.len(), 1);
    assert_eq!(newer_updates[0].reminder_deferred_until_unix_millis, None);

    // Matching validated publication clears the pending update immediately.
    let mut validated_publications = BTreeMap::new();
    validated_publications.insert(REPO_ID.to_owned(), REMOTE_REV.to_owned());
    let after_publish = store.available_updates_at(
        &catalog,
        &[installed],
        &validated_publications,
        Some(&models_dir),
        None,
        remind_after + 2,
    );
    assert!(after_publish.is_empty());
}

#[test]
fn should_resolve_only_catalog_or_verified_remote_revisions() {
    let catalog = sample_catalog();
    let store = ModelUpdateStore::in_memory();

    assert_eq!(
        store
            .resolve_approved_entry(&catalog, REPO_ID, CATALOG_REV)
            .expect("catalog pin should resolve")
            .revision(),
        CATALOG_REV
    );
    assert!(
        store
            .resolve_approved_entry(&catalog, REPO_ID, UNVERIFIED_REV)
            .is_none(),
        "unverified commit SHA must be rejected"
    );
    assert!(
        store
            .resolve_approved_entry(&catalog, REPO_ID, "main")
            .is_none(),
        "mutable branch name must be rejected"
    );

    store.record_verified_remote_revision(
        REPO_ID,
        VerifiedRemoteRevision {
            revision: REMOTE_REV.to_owned(),
            total_bytes: 3_333,
            last_modified: None,
            checked_at_unix_millis: 300,
        },
    );
    let resolved_remote = store
        .resolve_approved_entry(&catalog, REPO_ID, REMOTE_REV)
        .expect("verified remote revision should resolve");
    assert_eq!(resolved_remote.revision(), REMOTE_REV);
    assert_eq!(resolved_remote.approximate_size_bytes(), 3_333);
}

#[test]
fn should_suppress_downgrade_to_superseded_catalog_pin_but_prompt_when_catalog_moves_on() {
    let temp = TempDir::new().expect("temp dir");
    let models_dir = temp.path().join("models");
    let state_dir = temp.path().join("state");
    let installed_dir = models_dir.join(REPO_ID);
    let installed_at_remote = discovered_chat_model(
        "example-qwen",
        Some(REPO_ID),
        REMOTE_REV,
        &installed_dir.to_string_lossy(),
    );

    let store = ModelUpdateStore::in_state_directory(&state_dir);
    store.clear_after_publication(REPO_ID, REMOTE_REV, Some(CATALOG_REV));

    // Same catalog pin after restart must not prompt a downgrade.
    let restarted = ModelUpdateStore::in_state_directory(&state_dir);
    let same_catalog_updates = restarted.available_updates_at(
        &sample_catalog(),
        std::slice::from_ref(&installed_at_remote),
        &BTreeMap::new(),
        Some(&models_dir),
        None,
        2_000,
    );
    assert!(same_catalog_updates.is_empty());

    // When a later release moves the catalog pin to a brand-new commit, prompt again.
    let newer_catalog_rev = "3333333333333333333333333333333333333333";
    let newer_catalog = DownloadCatalog::parse_json(&format!(
        r#"{{"schema_version":7,"entries":[{{"huggingface_id":"{REPO_ID}","revision":"{newer_catalog_rev}","family":"qwen3_5","approximate_memory_bytes":2000,"role":"chat","approximate_size_bytes":1000,"public":true}}]}}"#
    ))
    .expect("newer catalog parses");
    let newer_catalog_updates = restarted.available_updates_at(
        &newer_catalog,
        &[installed_at_remote],
        &BTreeMap::new(),
        Some(&models_dir),
        None,
        2_000,
    );
    assert_eq!(newer_catalog_updates.len(), 1);
    assert_eq!(
        newer_catalog_updates[0].available_revision,
        newer_catalog_rev
    );
    assert_eq!(newer_catalog_updates[0].source, ModelUpdateSource::Catalog);
}
