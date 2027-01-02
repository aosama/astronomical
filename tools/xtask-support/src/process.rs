//! Shared subprocess execution helpers (`git`, `cargo`, `gh`, and generic
//! commands) with uniform contextual error formatting.

use std::path::Path;
use std::process::{Command, Output};

/// Executes `command`, returning stdout as UTF-8 on success or a contextual
/// error carrying the exit status and trimmed stderr on failure.
pub fn run_command_stdout(command: &mut Command, command_label: &str) -> Result<String, String> {
    let command_output = command
        .output()
        .map_err(|spawn_error| format!("{command_label} could not start: {spawn_error}"))?;
    stdout_from_output(command_output, command_label)
}

/// Converts a completed [`Output`] into UTF-8 stdout or a contextual error.
pub fn stdout_from_output(command_output: Output, command_label: &str) -> Result<String, String> {
    if !command_output.status.success() {
        let stderr_text = String::from_utf8_lossy(&command_output.stderr);
        let trimmed_stderr = stderr_text.trim();
        return if trimmed_stderr.is_empty() {
            Err(format!(
                "{command_label} failed ({})",
                command_output.status
            ))
        } else {
            Err(format!(
                "{command_label} failed ({}): {trimmed_stderr}",
                command_output.status
            ))
        };
    }
    Ok(String::from_utf8_lossy(&command_output.stdout).into_owned())
}

/// Runs `git -C <repository_root> <git_arguments...>` and returns stdout.
pub fn run_git_output(repository_root: &Path, git_arguments: &[&str]) -> Result<String, String> {
    let mut git_command = Command::new("git");
    git_command
        .arg("-C")
        .arg(repository_root)
        .args(git_arguments);
    run_command_stdout(&mut git_command, "git")
}

/// Runs `git -C <repository_root> <git_arguments...>` and returns whether it
/// exited with status 0.
pub fn run_git_succeeds(repository_root: &Path, git_arguments: &[&str]) -> bool {
    Command::new("git")
        .arg("-C")
        .arg(repository_root)
        .args(git_arguments)
        .output()
        .is_ok_and(|output| output.status.success())
}

/// Runs `gh <gh_arguments...>` and returns stdout on success.
pub fn run_gh_output(gh_arguments: &[&str]) -> Result<String, String> {
    let mut gh_command = Command::new("gh");
    gh_command.args(gh_arguments);
    run_command_stdout(&mut gh_command, "gh")
}

/// Splits UTF-8 or lossy command output into non-empty trimmed lines.
pub fn non_empty_trimmed_lines(raw_bytes: &[u8]) -> Vec<String> {
    String::from_utf8_lossy(raw_bytes)
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
#[path = "process_tests.rs"]
mod tests;
