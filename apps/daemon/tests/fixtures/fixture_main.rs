#![forbid(unsafe_code)]

//! Unified multi-mode test fixture executable for `astronomical-daemon`.
//!
//! Consolidates the stand-in test daemon and seven scripted worker fixtures
//! into one compiled Mach-O binary so Cargo links one fixture executable
//! instead of eight, while callers dispatch modes through `--fixture-mode` or
//! an `argv[0]` symlink preserving identical OS process, signal, and stdio
//! behavior.

use std::{path::Path, process::ExitCode};

mod delayed_engine_ready_worker;
mod fixture_chat_capabilities;
mod fixture_memory_limit_answers;
mod idle_worker;
mod loading_forever_worker;
mod mismatched_ready_worker;
mod replacement_ready_worker;
mod scripted_worker;
mod scripted_worker_cancellation;
mod scripted_worker_chat;
mod scripted_worker_decisions;
mod scripted_worker_image;
mod scripted_worker_output_fixtures;
mod scripted_worker_parallel_slots;
mod scripted_worker_single_shot;
mod scripted_worker_speech;
mod stderr_probe_worker;
mod test_daemon;

#[tokio::main]
async fn main() -> ExitCode {
    let mode_name = resolve_fixture_mode_name();
    match mode_name.as_str() {
        "astronomical-daemon-test-worker" => scripted_worker::run().await,
        "astronomical-daemon-idle-worker" => idle_worker::run().await,
        "astronomical-daemon-test-daemon" => match test_daemon::run().await {
            Ok(()) => ExitCode::SUCCESS,
            Err(daemon_error) => {
                eprintln!("test daemon failed: {daemon_error}");
                ExitCode::FAILURE
            }
        },
        "astronomical-daemon-loading-forever-worker" => {
            loading_forever_worker::run().await;
            ExitCode::SUCCESS
        }
        "astronomical-daemon-delayed-engine-ready-worker" => {
            delayed_engine_ready_worker::run().await;
            ExitCode::SUCCESS
        }
        "astronomical-daemon-mismatched-ready-worker" => {
            mismatched_ready_worker::run().await;
            ExitCode::SUCCESS
        }
        "astronomical-daemon-stderr-probe-worker" => stderr_probe_worker::run().await,
        "astronomical-daemon-replacement-ready-worker" => {
            match replacement_ready_worker::run().await {
                Ok(()) => ExitCode::SUCCESS,
                Err(worker_error) => {
                    eprintln!("replacement-ready worker failed: {worker_error}");
                    ExitCode::FAILURE
                }
            }
        }
        unknown_mode => {
            eprintln!("unknown astronomical-daemon-test-fixture mode: {unknown_mode}");
            ExitCode::FAILURE
        }
    }
}

const BUNDLED_FIXTURE_MODE_FILE_NAME: &str = ".astronomical-fixture-mode";

fn resolve_fixture_mode_name() -> String {
    let arguments: Vec<String> = std::env::args().collect();
    for argument_pair in arguments.windows(2) {
        if argument_pair[0] == "--fixture-mode" {
            return argument_pair[1].clone();
        }
    }
    if let Some(configured_mode) = read_sibling_fixture_mode_file(arguments.first()) {
        return configured_mode;
    }
    arguments
        .first()
        .and_then(|program_path| Path::new(program_path).file_stem())
        .and_then(|stem| stem.to_str())
        .unwrap_or("astronomical-daemon-test-fixture")
        .to_owned()
}

/// Synthetic app-bundle tests copy the fixture executable under the production
/// `astronomical-inference-worker` filename so `astronomicald` discovers its
/// sibling worker binary; a sibling configuration file selects the fixture mode
/// explicitly without environment variables.
fn read_sibling_fixture_mode_file(program_argument: Option<&String>) -> Option<String> {
    let executable_path = program_argument
        .map(Path::new)
        .filter(|path| {
            path.parent()
                .is_some_and(|parent| !parent.as_os_str().is_empty())
        })
        .map(Path::to_path_buf)
        .or_else(|| std::env::current_exe().ok())?;
    let mode_file_path = executable_path
        .parent()?
        .join(BUNDLED_FIXTURE_MODE_FILE_NAME);
    let raw_mode = std::fs::read_to_string(mode_file_path).ok()?;
    let trimmed_mode = raw_mode.trim();
    (!trimmed_mode.is_empty()).then(|| trimmed_mode.to_owned())
}
