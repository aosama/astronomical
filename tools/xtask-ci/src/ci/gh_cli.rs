//! Shared `gh` CLI invocation helper for CI cache maintenance commands.

/// Runs `gh` with `gh_arguments` and returns its stdout on success.
pub fn run_gh_output(gh_arguments: &[&str]) -> Result<String, String> {
    xtask_support::process::run_gh_output(gh_arguments)
}
