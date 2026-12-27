//! Unit and Unix-socket component tests for `astronomical ngram` parsing and streaming IPC.

use std::ffi::OsString;
use std::time::Duration;

use config::AstronomicalRuntimeInstance;
use ipc_protocol::{DaemonIpcListener, DaemonRequest, DaemonResponse};
use ngram_database_contract::{
    CompileBudgetMode, FactCompileStatus, NgramDaemonAction, SqlExecutionOutput,
};
use tempfile::tempdir;

use crate::arguments::UsageError;
use crate::verbs::ngram::{NgramDependencies, parse_ngram_command, run_ngram};

fn os_args(items: &[&str]) -> Vec<OsString> {
    items.iter().map(OsString::from).collect()
}

#[test]
fn should_parse_positive_negative_and_escaped_ngram_cli_subcommands() {
    // Negative: missing or unknown subcommand
    assert_eq!(
        parse_ngram_command(&[]),
        Err(UsageError::NgramSubcommandRequired)
    );
    assert_eq!(
        parse_ngram_command(&os_args(&["bogus"])),
        Err(UsageError::UnknownNgramSubcommand("bogus".to_owned()))
    );

    // Negative: delete without --id or --entity, and create without --name
    assert!(parse_ngram_command(&os_args(&["delete"])).is_err());
    assert!(parse_ngram_command(&os_args(&["create"])).is_err());

    // Positive: create explicit custom N-gram model
    let parsed_create = parse_ngram_command(&os_args(&[
        "create",
        "--from",
        "Qwen4-35B-Base",
        "--name",
        "Qwen4-35B-Custom",
    ]))
    .expect("parse create");
    assert_eq!(parsed_create.model_id.as_deref(), Some("Qwen4-35B-Base"));
    assert_eq!(
        parsed_create.action,
        NgramDaemonAction::CreateCustomModel {
            custom_model_id: "Qwen4-35B-Custom".to_owned(),
        }
    );

    // Boundary & positive: single-quote escaping in `insert`
    let parsed_insert = parse_ngram_command(&os_args(&[
        "insert",
        "--entity",
        "Rust's compiler",
        "--relation",
        "nightly version",
        "--value",
        "1.103.0",
        "--model",
        "Qwen4-35B",
        "--json",
    ]))
    .expect("parse insert");
    assert_eq!(parsed_insert.model_id.as_deref(), Some("Qwen4-35B"));
    assert!(parsed_insert.output_json);
    assert_eq!(
        parsed_insert.action,
        NgramDaemonAction::ExecuteSql {
            statement: "INSERT INTO ngram (entity, relation, value) VALUES ('Rust''s compiler', 'nightly version', '1.103.0')".to_owned(),
            budget_mode: CompileBudgetMode::RunUntilComplete,
        }
    );
}

#[tokio::test]
async fn should_stream_progress_to_stderr_and_render_completed_output_to_stdout() {
    let temp = tempdir().expect("tempdir");
    let socket_path = temp.path().join("daemon.sock");
    let mut listener = DaemonIpcListener::bind(socket_path.clone())
        .await
        .expect("bind unix socket");

    let server = tokio::spawn(async move {
        let accepted = listener.accept_connection().await.expect("accept");
        let (req, mut writer) = accepted
            .read_request()
            .await
            .expect("read")
            .expect("some req");
        assert!(matches!(req, DaemonRequest::NgramDatabase { .. }));
        writer
            .send_response(&DaemonResponse::NgramDatabaseProgress {
                message: "[compile 50% 4bit-STE] Step 17/34".to_owned(),
            })
            .await
            .unwrap();
        writer
            .send_response(&DaemonResponse::NgramDatabaseCompleted {
                model: "Qwen4-35B".to_owned(),
                output: Box::new(SqlExecutionOutput::Mutated {
                    verb: "INSERT".to_owned(),
                    affected_facts: Vec::new(),
                    restored_row_count: 0,
                    compile_status: FactCompileStatus::Locked,
                    status_message: "Locked all 6/6 phrasings in 12.0s.".to_owned(),
                }),
                elapsed_millis: 12_000,
            })
            .await
            .unwrap();
        writer.close().await.unwrap();
    });

    let args = parse_ngram_command(&os_args(&["sql", "SELECT * FROM ngram"])).unwrap();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut deps = NgramDependencies {
        candidate_socket_paths: vec![socket_path],
        runtime_instance: AstronomicalRuntimeInstance::Development,
        stdout: &mut stdout,
        stderr: &mut stderr,
        connect_timeout: Duration::from_secs(5),
        stage_timeout: Duration::from_secs(5),
    };
    run_ngram(&args, &mut deps).await.expect("run_ngram");
    server.await.unwrap();

    let stderr_str = String::from_utf8(stderr).unwrap();
    let stdout_str = String::from_utf8(stdout).unwrap();
    assert!(stderr_str.contains("[compile 50% 4bit-STE]"));
    assert!(stdout_str.contains("Locked all 6/6 phrasings"));
}
