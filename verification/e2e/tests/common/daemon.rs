//! Shared process-boundary plumbing for the root E2E journeys: spawning
//! the real daemon and fixture workers, HTTP probes, and instance config
//! fixtures.

use std::{net::SocketAddr, path::Path, process::Stdio, time::Duration};

use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::TcpStream,
    process::{Child, Command},
    time::{Instant, sleep, timeout},
};

use super::fidelity::ModelFidelity;

/// Writes the development `config.json` that both real- and scripted-fidelity
/// model journeys pass via `--state-directory`.
pub(crate) fn write_model_journey_instance_config(state_directory: &Path, model_root: &str) {
    let configuration_document = serde_json::json!({
        "$schema": "./astronomical-config.schema.json",
        "schema_version": 1,
        "runtime": {
            "model_directories": [model_root],
            "maximum_mlx_memory_gb": 2,
        },
        "chunking": {
            "prompt_processing_chunk_size_tokens": 2048,
        },
    });
    std::fs::write(
        state_directory.join("config.json"),
        serde_json::to_vec(&configuration_document).expect("instance config should serialize"),
    )
    .expect("instance config should be written");
}

/// Resolves the daemon binary for a model journey and verifies the sibling
/// worker binary exists in real fidelity.
pub(crate) fn resolve_model_journey_daemon_executable(fidelity: ModelFidelity) -> String {
    match fidelity {
        ModelFidelity::Real => {
            let daemon_executable_path = test_harness::workspace_binary("astronomicald")
                .to_string_lossy()
                .into_owned();
            let daemon_directory = Path::new(&daemon_executable_path)
                .parent()
                .expect("the daemon executable should have a parent directory");
            let worker_executable_path = daemon_directory.join("astronomical-inference-worker");
            assert!(
                worker_executable_path.is_file(),
                "the real worker binary must exist next to the daemon: build it first with \
                 `cargo build -p astronomical-inference-worker` (expected {})",
                worker_executable_path.display()
            );
            daemon_executable_path
        }
        ModelFidelity::Scripted => {
            test_harness::workspace_binary("astronomical-daemon-test-daemon")
                .to_string_lossy()
                .into_owned()
        }
    }
}

/// Spawns a model-journey daemon and returns `(child, listening_address, stderr_tail_task)`.
pub(crate) async fn spawn_model_journey_daemon(
    state_directory: &Path,
    isolated_home: &Path,
    fidelity: ModelFidelity,
    scripted_ready_model_id: &str,
    scripted_discovered_image_model_id: Option<&str>,
) -> (Child, SocketAddr, tokio::task::JoinHandle<Vec<String>>) {
    let daemon_executable_path = resolve_model_journey_daemon_executable(fidelity);
    let mut daemon_spawn_command = Command::new(daemon_executable_path);
    daemon_spawn_command
        .args(["--instance", "development", "--state-directory"])
        .arg(state_directory)
        .env("HOME", isolated_home)
        .env_remove("ASTRONOMICAL_TEST_WORKER_EXECUTABLE_PATH")
        .env_remove("ASTRONOMICAL_TEST_WORKER_READY_MODEL_ID")
        .env_remove("ASTRONOMICAL_TEST_DAEMON_DISCOVERED_IMAGE_MODEL_ID")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if fidelity == ModelFidelity::Scripted {
        daemon_spawn_command
            .env(
                "ASTRONOMICAL_TEST_WORKER_EXECUTABLE_PATH",
                test_harness::workspace_binary("astronomical-daemon-test-worker"),
            )
            .env(
                "ASTRONOMICAL_TEST_WORKER_READY_MODEL_ID",
                scripted_ready_model_id,
            );
        if let Some(image_model_id) = scripted_discovered_image_model_id {
            daemon_spawn_command.env(
                "ASTRONOMICAL_TEST_DAEMON_DISCOVERED_IMAGE_MODEL_ID",
                image_model_id,
            );
        }
    }
    let mut daemon_process = daemon_spawn_command
        .spawn()
        .expect("the daemon process should start");
    let daemon_stderr = daemon_process
        .stderr
        .take()
        .expect("daemon stderr should be captured");
    let daemon_diagnostics = tokio::spawn(async move {
        let mut diagnostics_tail = Vec::new();
        let mut stderr_lines = BufReader::new(daemon_stderr).lines();
        while let Ok(Some(diagnostic_line)) = stderr_lines.next_line().await {
            if diagnostics_tail.len() == 20 {
                diagnostics_tail.remove(0);
            }
            diagnostics_tail.push(diagnostic_line);
        }
        diagnostics_tail
    });
    let daemon_stdout = daemon_process
        .stdout
        .take()
        .expect("daemon stdout should be captured");
    let mut stdout_lines = BufReader::new(daemon_stdout).lines();
    let startup_line = timeout(DAEMON_STARTUP_LINE_GUARD, stdout_lines.next_line())
        .await
        .expect("the daemon should report its endpoint")
        .expect("daemon startup output should be readable")
        .expect("daemon startup output should not end");
    let daemon_address = startup_line
        .strip_prefix(DAEMON_STARTUP_PREFIX)
        .unwrap_or_else(|| {
            panic!(
                "the daemon should report the expected startup prefix, received {startup_line:?}"
            )
        })
        .parse()
        .expect("the daemon address should parse");
    (daemon_process, daemon_address, daemon_diagnostics)
}

/// Sends `SIGTERM` to a spawned daemon and asserts it exits cleanly.
pub(crate) async fn terminate_daemon_cleanly(daemon_process: &mut Child) {
    let process_id = daemon_process.id().expect("the daemon should still run");
    let terminate_status = std::process::Command::new("kill")
        .args(["-TERM", &process_id.to_string()])
        .status()
        .expect("the test should send SIGTERM");
    assert!(terminate_status.success());
    let daemon_exit = daemon_process
        .wait()
        .await
        .expect("the daemon should be reaped after termination");
    assert!(
        daemon_exit.success(),
        "the daemon should shut down cleanly, exited with {daemon_exit}"
    );
}

/// How long a spawned daemon may take to print its startup line. The wait
/// only catches a daemon that never starts, so a longer one costs a passing
/// run nothing; three seconds proved too short on the macOS CI runner under
/// the full suite's parallel load.
const DAEMON_STARTUP_LINE_GUARD: Duration = Duration::from_secs(30);

pub(crate) const DAEMON_STARTUP_PREFIX: &str = "astronomicald listening on http://";
pub(crate) const TEST_WORKER_READY_MODEL_ID_ENVIRONMENT_VARIABLE: &str =
    "ASTRONOMICAL_TEST_WORKER_READY_MODEL_ID";
pub(crate) const DELAYED_MALFORMED_OUTPUT_MODEL_ID: &str =
    "astronomical/delayed-malformed-output-fixture";
pub(crate) const RESPONSES_FIXTURE_MODEL_ID: &str = "astronomical/accepted-chat-fixture";

pub(crate) async fn spawn_daemon(daemon_executable_path: &str) -> (Child, SocketAddr) {
    spawn_daemon_with_worker_ready_model(daemon_executable_path, None, None).await
}

pub(crate) async fn spawn_daemon_with_worker_ready_model(
    daemon_executable_path: &str,
    worker_executable_path: Option<&str>,
    worker_ready_model_id: Option<&str>,
) -> (Child, SocketAddr) {
    let temp_home = tempfile::tempdir().expect("temp home should be created");
    // The resolver validates `astro_ssd_prompt_cache` policy before binding the listener.
    // Keep this fixture valid so individual tests isolate the worker behavior
    // they intend to exercise.
    write_v1_config(
        temp_home.path(),
        r#"{"chunking":{"prompt_processing_chunk_size_tokens":2048}}"#,
    );
    let mut daemon_command = Command::new(daemon_executable_path);
    daemon_command
        .args(["--instance", "development", "--state-directory"])
        .arg(temp_home.path().join(".astronomical-dev"))
        .env("HOME", temp_home.path())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(worker_executable_path) = worker_executable_path {
        daemon_command.env(
            "ASTRONOMICAL_TEST_WORKER_EXECUTABLE_PATH",
            worker_executable_path,
        );
    }
    if let Some(worker_ready_model_id) = worker_ready_model_id {
        daemon_command.env(
            TEST_WORKER_READY_MODEL_ID_ENVIRONMENT_VARIABLE,
            worker_ready_model_id,
        );
    } else {
        daemon_command.env_remove(TEST_WORKER_READY_MODEL_ID_ENVIRONMENT_VARIABLE);
    }
    let mut daemon_process = daemon_command
        .spawn()
        .expect("the daemon process should start");
    let daemon_stdout = daemon_process
        .stdout
        .take()
        .expect("the daemon should expose stdout");
    let mut daemon_stdout_lines = BufReader::new(daemon_stdout).lines();
    let startup_line = timeout(DAEMON_STARTUP_LINE_GUARD, daemon_stdout_lines.next_line())
        .await
        .expect("the daemon should print its startup line")
        .expect("daemon stdout should remain readable")
        .expect("the startup line should exist");
    let daemon_address = startup_line
        .strip_prefix(DAEMON_STARTUP_PREFIX)
        .expect("the startup line should contain the address")
        .parse::<SocketAddr>()
        .expect("the daemon address should parse");
    (daemon_process, daemon_address)
}

pub(crate) async fn post_streaming_chat_completion(
    daemon_address: SocketAddr,
    model_id: &str,
) -> String {
    let request_body = format!(
        r#"{{"model":"{model_id}","messages":[{{"role":"user","content":"hello"}}],"stream":true,"max_tokens":16}}"#
    );
    let mut daemon_connection = TcpStream::connect(daemon_address)
        .await
        .expect("the daemon should accept a local chat connection");
    daemon_connection
        .write_all(
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {daemon_address}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                request_body.len(),
                request_body
            )
            .as_bytes(),
        )
        .await
        .expect("the chat request should be written");
    let mut chat_response = String::new();
    daemon_connection
        .read_to_string(&mut chat_response)
        .await
        .expect("the chat response should be readable");
    chat_response
}

pub(crate) async fn post_response(daemon_address: SocketAddr, stream: bool) -> String {
    let request_body =
        format!(r#"{{"model":"{RESPONSES_FIXTURE_MODEL_ID}","input":"hello","stream":{stream}}}"#);
    let mut daemon_connection = TcpStream::connect(daemon_address)
        .await
        .expect("the daemon should accept a local Responses connection");
    daemon_connection
        .write_all(
            format!(
                "POST /v1/responses HTTP/1.1\r\nHost: {daemon_address}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                request_body.len(),
                request_body
            )
            .as_bytes(),
        )
        .await
        .expect("the Responses request should be written");
    let mut responses_response = String::new();
    daemon_connection
        .read_to_string(&mut responses_response)
        .await
        .expect("the Responses response should be readable");
    responses_response
}

pub(crate) async fn get_endpoint(daemon_address: SocketAddr, endpoint_path: &str) -> String {
    let mut daemon_connection = TcpStream::connect(daemon_address)
        .await
        .expect("the daemon should accept a local connection");
    daemon_connection
        .write_all(
            format!(
                "GET {endpoint_path} HTTP/1.1\r\nHost: {daemon_address}\r\nConnection: close\r\n\r\n"
            )
            .as_bytes(),
        )
        .await
        .expect("the endpoint request should be written");
    let mut endpoint_response = String::new();
    daemon_connection
        .read_to_string(&mut endpoint_response)
        .await
        .expect("the endpoint response should be readable");
    endpoint_response
}

pub(crate) async fn post_empty_endpoint(daemon_address: SocketAddr, endpoint_path: &str) -> String {
    let mut daemon_connection = TcpStream::connect(daemon_address)
        .await
        .expect("the daemon should accept a local connection");
    daemon_connection
        .write_all(
            format!(
                "POST {endpoint_path} HTTP/1.1\r\nHost: {daemon_address}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            )
            .as_bytes(),
        )
        .await
        .expect("the endpoint request should be written");
    let mut endpoint_response = String::new();
    daemon_connection
        .read_to_string(&mut endpoint_response)
        .await
        .expect("the endpoint response should be readable");
    endpoint_response
}

pub(crate) async fn spawn_actual_instance_daemon(
    daemon_executable_path: &str,
    runtime_instance: &str,
    state_directory: &Path,
) -> (Child, SocketAddr) {
    let mut daemon_process = Command::new(daemon_executable_path)
        .args(["--instance", runtime_instance, "--state-directory"])
        .arg(state_directory)
        .env_remove("ASTRONOMICAL_TEST_WORKER_EXECUTABLE_PATH")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("instance daemon should start");
    let stdout = daemon_process
        .stdout
        .take()
        .expect("daemon stdout should be captured");
    let mut stdout_lines = BufReader::new(stdout).lines();
    let startup_line = timeout(DAEMON_STARTUP_LINE_GUARD, stdout_lines.next_line())
        .await
        .expect("daemon should report its endpoint")
        .expect("daemon startup output should be readable")
        .expect("daemon startup output should not end");
    let daemon_address = startup_line
        .strip_prefix(DAEMON_STARTUP_PREFIX)
        .expect("daemon should report the expected startup prefix")
        .parse()
        .expect("daemon address should parse");
    (daemon_process, daemon_address)
}

pub(crate) async fn wait_until_endpoint_contains(
    daemon_address: SocketAddr,
    endpoint_path: &str,
    expected_response_fragment: &str,
    maximum_wait_duration: Duration,
) -> String {
    let status_deadline = Instant::now() + maximum_wait_duration;
    let mut latest_endpoint_response = String::new();
    while Instant::now() < status_deadline {
        latest_endpoint_response = get_endpoint(daemon_address, endpoint_path).await;
        if latest_endpoint_response.contains(expected_response_fragment) {
            return latest_endpoint_response;
        }
        sleep(Duration::from_millis(25)).await;
    }
    panic!(
        "endpoint {endpoint_path} did not contain {expected_response_fragment:?}; latest response: {latest_endpoint_response}"
    );
}

pub(crate) fn terminate_daemon(daemon_process: &Child) {
    let process_id = daemon_process.id().expect("the daemon should still run");
    let terminate_status = std::process::Command::new("kill")
        .args(["-TERM", &process_id.to_string()])
        .status()
        .expect("the test should send SIGTERM");
    assert!(terminate_status.success());
}

pub(crate) fn write_v1_config(home_directory: &Path, configured_fields_json: &str) {
    let configured_fields: serde_json::Value = serde_json::from_str(configured_fields_json)
        .expect("the partial daemon config should be valid JSON");
    let mut config_document = serde_json::json!({
        "$schema": "./astronomical-config.schema.json",
        "schema_version": 1,
        "runtime": { "model_directories": [] }
    });
    for (field_name, field_value) in configured_fields
        .as_object()
        .expect("the partial daemon config should be an object")
    {
        config_document
            .as_object_mut()
            .expect("the v1 daemon config should be an object")
            .insert(field_name.clone(), field_value.clone());
    }
    write_raw_config(
        home_directory,
        &serde_json::to_string_pretty(&config_document)
            .expect("the daemon config should serialize"),
    );
}

pub(crate) fn write_raw_config(home_directory: &Path, config_json: &str) {
    let config_directory = home_directory.join(".astronomical-dev");
    std::fs::create_dir_all(&config_directory).expect("config directory should be created");
    std::fs::write(config_directory.join("config.json"), config_json)
        .expect("config file should be written");
}

pub(crate) fn write_instance_config(state_directory: &Path) {
    // The eager startup worker composes a machine-scale ceiling when no
    // ceiling is configured; a small pinned ceiling keeps parallel lifecycle
    // assertions inside their exit budgets on every machine.
    std::fs::write(
        state_directory.join("config.json"),
        r#"{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{"model_directories":[],"maximum_mlx_memory_gb":2},"chunking":{"prompt_processing_chunk_size_tokens":2048}}"#,
    )
    .expect("instance config should be written");
}
