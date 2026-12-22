//! The `astronomical respond --schema` daemon journeys: the schema file
//! reaching the daemon verbatim and the fail-fast ordering before daemon
//! contact. The pure `--schema` file-reading rules live in
//! `src/respond_schema_tests.rs`; these journeys are split from
//! `respond_command.rs` to keep that file under the size limit.

use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

use astronomical_cli::RespondError;
use tokio::time::timeout;

use super::respond_dependency_fixtures::{
    resident_default_stub_config, respond_dependencies, run_respond_in_directory,
};
use crate::integration::support::environment::{
    TEST_TIMEOUT, fresh_test_directory, respond_arguments_with_schema,
};

#[tokio::test]
async fn should_send_the_schema_file_text_to_the_daemon() {
    let test_directory = fresh_test_directory("respond", "schema");
    let schema_path = test_directory.join("answer-schema.json");
    let schema_text = "{\"type\":\"object\",\"properties\":{\"answer\":{\"type\":\"string\"}},\"required\":[\"answer\"]}";
    std::fs::write(&schema_path, schema_text).expect("the schema file should be writable");

    let schema_capture = Arc::new(Mutex::new(None));
    let mut stub_config = resident_default_stub_config();
    stub_config.schema_capture = schema_capture.clone();
    let capture = run_respond_in_directory(
        &test_directory,
        stub_config,
        &respond_arguments_with_schema("Reply as one JSON object", Some(schema_path)),
    )
    .await;
    capture
        .outcome
        .expect("the respond journey should complete against the stub daemon");

    let captured = schema_capture
        .lock()
        .expect("the schema capture lock should stay live")
        .take();
    assert_eq!(
        captured.as_deref(),
        Some(schema_text),
        "the schema text the user supplied must reach the daemon verbatim"
    );
    let _ = std::fs::remove_dir_all(&test_directory);
}

/// A missing schema file fails fast in the CLI, before any daemon contact:
/// the socket path below is unreachable on purpose to prove the ordering.
#[tokio::test]
async fn should_fail_before_connecting_when_the_schema_file_is_missing() {
    let test_directory = fresh_test_directory("respond", "schema-missing");
    let missing_schema_path = test_directory.join("absent-schema.json");
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut respond_dependencies = respond_dependencies(
        vec![PathBuf::from("/nonexistent/ast-schema.sock")],
        &mut stdout,
        &mut stderr,
    );

    let respond_outcome = timeout(
        TEST_TIMEOUT,
        astronomical_cli::run_respond(
            &respond_arguments_with_schema("Say hello", Some(missing_schema_path.clone())),
            &mut respond_dependencies,
        ),
    )
    .await
    .expect("the schema read should finish inside the test timeout");
    match respond_outcome {
        Err(RespondError::SchemaReadFailed { path, .. }) => {
            assert_eq!(path, missing_schema_path)
        }
        other => panic!("expected a schema read failure, got {other:?}"),
    }
    assert!(stdout.is_empty(), "no answer text should reach stdout");

    let _ = std::fs::remove_dir_all(&test_directory);
}
