//! Shared `gh` CLI invocation helper for CI cache maintenance commands.

use std::process::Command;

/// Runs `gh` with `gh_arguments` and returns its stdout on success.
pub(super) fn run_gh_output(gh_arguments: &[&str]) -> Result<String, String> {
    let gh_output = Command::new("gh")
        .args(gh_arguments)
        .output()
        .map_err(|spawn_error| format!("gh failed to start: {spawn_error}"))?;
    if !gh_output.status.success() {
        return Err(format!(
            "gh api failed with {}: {}",
            gh_output.status,
            String::from_utf8_lossy(&gh_output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&gh_output.stdout).into_owned())
}
