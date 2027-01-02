//! Canonical `cargo metadata --format-version 1` loader shared across all
//! tooling crates, retiring duplicated metadata invocations and JSON parsers.

use std::path::Path;
use std::process::Command;

use serde_json::Value;

use crate::process::run_command_stdout;

/// Runs `cargo metadata --no-deps --format-version 1` rooted at
/// `repository_root` and returns the raw JSON string.
pub fn run_cargo_metadata_no_deps_text(repository_root: &Path) -> Result<String, String> {
    let mut metadata_command = Command::new("cargo");
    metadata_command
        .args([
            "metadata",
            "--no-deps",
            "--format-version",
            "1",
            "--manifest-path",
        ])
        .arg(repository_root.join("Cargo.toml"))
        .current_dir(repository_root);
    run_command_stdout(&mut metadata_command, "cargo metadata")
}

/// Runs `cargo metadata --format-version 1` (including transitive dependencies)
/// rooted at `repository_root` and returns the raw JSON string.
pub fn run_cargo_metadata_full_text(repository_root: &Path) -> Result<String, String> {
    let mut metadata_command = Command::new("cargo");
    metadata_command
        .args(["metadata", "--format-version", "1", "--manifest-path"])
        .arg(repository_root.join("Cargo.toml"))
        .current_dir(repository_root);
    run_command_stdout(&mut metadata_command, "cargo metadata")
}

/// Runs `cargo metadata --no-deps --format-version 1` and parses the JSON.
pub fn read_workspace_metadata_value(repository_root: &Path) -> Result<Value, String> {
    let metadata_text = run_cargo_metadata_no_deps_text(repository_root)?;
    parse_cargo_metadata_value(&metadata_text)
}

/// Parses a `cargo metadata --format-version 1` JSON document.
pub fn parse_cargo_metadata_value(metadata_json_text: &str) -> Result<Value, String> {
    serde_json::from_str(metadata_json_text)
        .map_err(|parse_error| format!("cargo metadata is not valid JSON: {parse_error}"))
}

#[cfg(test)]
#[path = "workspace_metadata_tests.rs"]
mod tests;
