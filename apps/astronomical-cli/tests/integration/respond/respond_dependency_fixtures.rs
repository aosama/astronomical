//! The dependency set and default stub daemon every `respond` journey starts
//! from. Zero test cases live here.

use std::{
    io::Write,
    path::{Path, PathBuf},
};

use astronomical_cli::{RespondArguments, RespondDependencies, RespondError};
use config::AstronomicalRuntimeInstance;
use tokio::time::timeout;

use crate::integration::support::environment::{
    DOWNLOAD_POLL_INTERVAL, SOCKET_FILE_NAME, TEST_TIMEOUT, fresh_test_directory,
};
use crate::integration::support::stub_daemon::{
    StubDaemonConfig, StubInstalledModel, spawn_stub_daemon,
};

pub(super) struct RespondRunCapture {
    pub(super) outcome: Result<(), RespondError>,
    pub(super) stdout: String,
    pub(super) stderr: String,
}

/// Spawns a stub daemon in a fresh scratch directory, runs `run_respond` under
/// `TEST_TIMEOUT`, tears down the daemon and scratch directory, and returns the
/// captured outcome and rendered streams.
pub(super) async fn run_respond_against_stub(
    case_name: &str,
    stub_config: StubDaemonConfig,
    arguments: &RespondArguments,
) -> RespondRunCapture {
    let test_directory = fresh_test_directory("respond", case_name);
    let capture = run_respond_in_directory(&test_directory, stub_config, arguments).await;
    let _ = std::fs::remove_dir_all(&test_directory);
    capture
}

/// Runs `run_respond` against a stub daemon bound inside an existing scratch
/// `test_directory` (useful when the test writes fixture files there first).
pub(super) async fn run_respond_in_directory(
    test_directory: &Path,
    stub_config: StubDaemonConfig,
    arguments: &RespondArguments,
) -> RespondRunCapture {
    let socket_path = test_directory.join(SOCKET_FILE_NAME);
    let stub_daemon_task = spawn_stub_daemon(socket_path.clone(), stub_config);
    let mut stdout_bytes = Vec::new();
    let mut stderr_bytes = Vec::new();
    let mut dependencies =
        respond_dependencies(vec![socket_path], &mut stdout_bytes, &mut stderr_bytes);
    let outcome = timeout(
        TEST_TIMEOUT,
        astronomical_cli::run_respond(arguments, &mut dependencies),
    )
    .await
    .expect("the respond journey should finish inside the test timeout");
    stub_daemon_task.abort();
    RespondRunCapture {
        outcome,
        stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
    }
}

/// Journeys that need a different silence bound or poll interval overwrite
/// those fields on the returned value instead of rebuilding the whole set.
pub(super) fn respond_dependencies<'a>(
    candidate_socket_paths: Vec<PathBuf>,
    stdout: &'a mut Vec<u8>,
    stderr: &'a mut Vec<u8>,
) -> RespondDependencies<'a> {
    RespondDependencies {
        candidate_socket_paths,
        runtime_instance: AstronomicalRuntimeInstance::Development,
        stdout: stdout as &mut dyn Write,
        stderr: stderr as &mut dyn Write,
        request_timeout: TEST_TIMEOUT,
        download_stall_bound: TEST_TIMEOUT,
        download_poll_interval: DOWNLOAD_POLL_INTERVAL,
        daemon_work_poll_interval: DOWNLOAD_POLL_INTERVAL,
        model_load_stall_bound: TEST_TIMEOUT,
    }
}

/// Stub that has one resident chat model and names it as the effective
/// default: the no-flag resolution path.
pub(super) fn resident_default_stub_config() -> StubDaemonConfig {
    StubDaemonConfig {
        installed_models: vec![StubInstalledModel::chat("test/local-chatter", true)],
        default_model_id: Some("test/local-chatter".to_owned()),
        chat_fragments: vec!["Hello".to_owned(), " world".to_owned()],
        ..Default::default()
    }
}
