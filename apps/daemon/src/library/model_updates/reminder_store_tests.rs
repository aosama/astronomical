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
    assert!(store.load().is_empty());

    store
        .defer(REPO_ID, FIRST_REVISION, 1_000_000)
        .expect("first deferral should save");
    assert_eq!(
        store.load().get(REPO_ID),
        Some(&DeferredModelUpdateRecord {
            revision: FIRST_REVISION.to_owned(),
            remind_after_unix_millis: 1_000_000,
        })
    );

    store
        .defer(REPO_ID, SECOND_REVISION, 2_000_000)
        .expect("later deferral should overwrite");
    assert_eq!(
        store.load().get(REPO_ID),
        Some(&DeferredModelUpdateRecord {
            revision: SECOND_REVISION.to_owned(),
            remind_after_unix_millis: 2_000_000,
        })
    );

    store.clear(REPO_ID).expect("clear should remove record");
    assert!(store.load().is_empty());
}

#[test]
fn should_reject_invalid_repository_or_revision_inputs() {
    let temp_dir = TempDir::new().expect("temp dir should create");
    let store = ModelUpdateReminderStore::in_state_directory(temp_dir.path());

    assert!(store.defer("../escape", FIRST_REVISION, 1_000).is_err());
    assert!(store.defer(REPO_ID, "main", 1_000).is_err());
    assert!(store.load().is_empty());
}

#[test]
fn should_fail_soft_on_corrupted_or_wrong_version_reminder_file() {
    let temp_dir = TempDir::new().expect("temp dir should create");
    let file_path = temp_dir.path().join("deferred-model-updates.json");
    fs::write(&file_path, b"not json").expect("write corrupted file");

    let store = ModelUpdateReminderStore::in_state_directory(temp_dir.path());
    assert!(store.load().is_empty());

    fs::write(&file_path, br#"{"version":99,"deferred":{}}"#).expect("write future version");
    assert!(store.load().is_empty());
}
