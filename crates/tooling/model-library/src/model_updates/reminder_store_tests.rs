use std::fs;

use tempfile::TempDir;

use super::{DeferredModelUpdateRecord, ModelUpdateReminderStore};

const REPO_ID: &str = "ahmedihamdy/Ternary-Bonsai-2-2B-ANE";
const FIRST_REVISION: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const SECOND_REVISION: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

#[test]
fn should_persist_extend_and_clear_temporary_update_reminders() {
    let temp_dir = TempDir::new().expect("temp dir should create");
    let store = ModelUpdateReminderStore::in_state_directory(temp_dir.path());
    assert!(store.load_state().deferred.is_empty());

    store
        .defer(REPO_ID, FIRST_REVISION, 1_000_000)
        .expect("first deferral should save");
    assert_eq!(
        store.load_state().deferred.get(REPO_ID),
        Some(&DeferredModelUpdateRecord {
            revision: FIRST_REVISION.to_owned(),
            remind_after_unix_millis: 1_000_000,
        })
    );

    store
        .defer(REPO_ID, SECOND_REVISION, 2_000_000)
        .expect("later deferral should overwrite");
    assert_eq!(
        store.load_state().deferred.get(REPO_ID),
        Some(&DeferredModelUpdateRecord {
            revision: SECOND_REVISION.to_owned(),
            remind_after_unix_millis: 2_000_000,
        })
    );

    store.clear(REPO_ID).expect("clear should remove record");
    assert!(store.load_state().deferred.is_empty());
}

#[test]
fn should_reject_invalid_repository_or_revision_inputs() {
    let temp_dir = TempDir::new().expect("temp dir should create");
    let store = ModelUpdateReminderStore::in_state_directory(temp_dir.path());

    assert!(store.defer("../escape", FIRST_REVISION, 1_000).is_err());
    assert!(store.defer(REPO_ID, "main", 1_000).is_err());
    assert!(store.load_state().deferred.is_empty());
}

#[test]
fn should_fail_soft_on_corrupted_or_wrong_version_reminder_file() {
    let temp_dir = TempDir::new().expect("temp dir should create");
    let file_path = temp_dir.path().join("deferred-model-updates.json");
    fs::write(&file_path, b"not json").expect("write corrupted file");

    let store = ModelUpdateReminderStore::in_state_directory(temp_dir.path());
    assert!(store.load_state().deferred.is_empty());

    fs::write(&file_path, br#"{"version":99,"deferred":{}}"#).expect("write future version");
    assert!(store.load_state().deferred.is_empty());
}

#[test]
fn should_persist_superseded_catalog_records_alongside_reminders_and_clear_on_match() {
    let temp_dir = TempDir::new().expect("temp dir should create");
    let store = ModelUpdateReminderStore::in_state_directory(temp_dir.path());

    store
        .defer(REPO_ID, SECOND_REVISION, 5_000_000)
        .expect("deferral should save");
    store
        .record_superseded_catalog(REPO_ID, SECOND_REVISION, FIRST_REVISION)
        .expect("superseded catalog record should save");

    let loaded = store.load_state();
    assert_eq!(loaded.deferred.len(), 1);
    assert_eq!(
        loaded.superseded_catalog.get(REPO_ID),
        Some(&super::SupersededCatalogRecord {
            installed_revision: SECOND_REVISION.to_owned(),
            superseded_catalog_revision: FIRST_REVISION.to_owned(),
        })
    );

    // Matching catalog revision clears the superseded record while preserving reminders.
    store
        .record_superseded_catalog(REPO_ID, FIRST_REVISION, FIRST_REVISION)
        .expect("equal revision should clear superseded catalog record");
    let after_clear = store.load_state();
    assert_eq!(after_clear.deferred.len(), 1);
    assert!(after_clear.superseded_catalog.is_empty());

    // Invalid inputs are rejected.
    assert!(
        store
            .record_superseded_catalog("../escape", SECOND_REVISION, FIRST_REVISION)
            .is_err()
    );
    assert!(
        store
            .record_superseded_catalog(REPO_ID, "main", FIRST_REVISION)
            .is_err()
    );
}
