use std::fs;

use crate::config_error::AstronomicalConfigError;

use super::{commit_user_config_transaction, prepare_user_config_transaction};

#[test]
fn should_prepare_and_commit_into_an_empty_state_directory_with_adjacent_schema() {
    let temporary_directory = tempfile::tempdir().expect("temporary state directory");
    let prepared_transaction =
        prepare_user_config_transaction(temporary_directory.path(), |user_config| {
            user_config.runtime.default_model = Some("Qwen3.5-2B-4bit".to_owned());
        })
        .expect("transaction prepares cleanly");
    assert!(prepared_transaction.prior_config_bytes.is_none());

    commit_user_config_transaction(temporary_directory.path(), &prepared_transaction)
        .expect("transaction commits cleanly");

    assert!(temporary_directory.path().join("config.json").is_file());
    assert!(
        temporary_directory
            .path()
            .join("astronomical-config.schema.json")
            .is_file()
    );
}

#[test]
fn should_refuse_commit_when_config_file_changed_after_prepare() {
    let temporary_directory = tempfile::tempdir().expect("temporary state directory");
    let prepared_transaction =
        prepare_user_config_transaction(temporary_directory.path(), |user_config| {
            user_config.runtime.maximum_mlx_memory_gb = Some(16);
        })
        .expect("transaction prepares cleanly");

    fs::write(
        temporary_directory.path().join("config.json"),
        b"{\"$schema\":\"./astronomical-config.schema.json\",\"schema_version\":1}\n",
    )
    .expect("concurrent edit writes");

    let commit_error =
        commit_user_config_transaction(temporary_directory.path(), &prepared_transaction)
            .expect_err("concurrent edit must reject stale commit");
    assert!(matches!(
        commit_error,
        AstronomicalConfigError::ConfigChangedDuringUpdate
    ));
}

#[test]
fn should_reject_invalid_candidate_mutation_without_creating_config_file() {
    let temporary_directory = tempfile::tempdir().expect("temporary state directory");
    let invalid_mutation_error =
        prepare_user_config_transaction(temporary_directory.path(), |user_config| {
            user_config
                .runtime
                .model_directories
                .push("relative/models".into());
        })
        .expect_err("relative model_directories path must fail validation");
    assert!(matches!(
        invalid_mutation_error,
        AstronomicalConfigError::PathMustBeAbsolute { .. }
    ));
    assert!(!temporary_directory.path().join("config.json").exists());
}
