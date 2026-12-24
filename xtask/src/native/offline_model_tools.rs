//! Forwards offline model-preparation and trace-replay subcommands from
//! `cargo xtask` to the standalone `offline-model-tools` workspace crate
//! (issue #3198), keeping `xtask` free of model-engine, hardware, and
//! tokenizer dependencies while preserving every existing CLI entrypoint.
//!
//! Like the other late-dispatched commands in `xtask/src/main.rs`, forwarded
//! commands resolve the repository root from the checkout rather than a
//! leading `--repository-root` override.

use std::path::Path;
use std::process::{Command, ExitCode};

const OFFLINE_MODEL_TOOLS_PACKAGE: &str = "offline-model-tools";

/// Builds the `cargo run` argument list for forwarding `subcommand_name` to
/// `offline-model-tools`, preserving release optimization when `xtask` itself
/// runs under `--release`. Omits `--quiet` so cold builds of engine crates stay
/// visible, and omits `--locked` so local edits before a lockfile refresh work.
pub(crate) fn cargo_run_arguments(
    repository_root: &Path,
    subcommand_name: &str,
    subcommand_arguments: &[String],
    should_use_release_profile: bool,
) -> Vec<String> {
    let manifest_path = repository_root.join("Cargo.toml");
    let mut cargo_arguments = vec![
        "run".to_owned(),
        "--manifest-path".to_owned(),
        manifest_path.to_string_lossy().into_owned(),
    ];
    if should_use_release_profile {
        cargo_arguments.push("--release".to_owned());
    }
    cargo_arguments.extend([
        "-p".to_owned(),
        OFFLINE_MODEL_TOOLS_PACKAGE.to_owned(),
        "--".to_owned(),
        "--repository-root".to_owned(),
        repository_root.to_string_lossy().into_owned(),
        subcommand_name.to_owned(),
    ]);
    cargo_arguments.extend(subcommand_arguments.iter().cloned());
    cargo_arguments
}

pub(crate) fn run(
    repository_root: &Path,
    subcommand_name: &str,
    subcommand_arguments: &[String],
) -> ExitCode {
    let cargo_arguments = cargo_run_arguments(
        repository_root,
        subcommand_name,
        subcommand_arguments,
        !cfg!(debug_assertions),
    );
    execute_forwarded_cargo_command(
        subcommand_name,
        OFFLINE_MODEL_TOOLS_PACKAGE,
        &cargo_arguments,
    )
}

/// Executes a forwarded `cargo run` invocation for a standalone tooling crate,
/// preserving its child exit code.
pub(crate) fn execute_forwarded_cargo_command(
    subcommand_label: &str,
    package_name: &str,
    cargo_arguments: &[String],
) -> ExitCode {
    match Command::new("cargo").args(cargo_arguments).status() {
        Ok(command_status) => match command_status.code() {
            Some(exit_code) => u8::try_from(exit_code).map_or(ExitCode::FAILURE, ExitCode::from),
            None => ExitCode::FAILURE,
        },
        Err(spawn_error) => {
            eprintln!(
                "[{subcommand_label}] failed to start cargo for {package_name}: {spawn_error}"
            );
            ExitCode::FAILURE
        }
    }
}
