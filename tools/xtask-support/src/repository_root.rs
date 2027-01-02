//! Repository-root resolution and `--repository-root PATH` / environment
//! override parsing shared by every tooling binary (`xtask`, `xtask-ci`,
//! `xtask-checks`, `xtask-app`).

use std::path::{Path, PathBuf};

/// Environment override used by disposable-target journeys when invoking a
/// tooling binary against an isolated checkout.
pub const DISPOSABLE_REPOSITORY_ROOT_ENV: &str = "ASTRONOMICAL_DISPOSABLE_REPOSITORY_ROOT";

/// Resolves the Astronomical workspace root by walking upward from the current
/// working directory (or from `CARGO_MANIFEST_DIR` when launched via Cargo).
pub fn resolve_repository_root() -> PathBuf {
    if let Ok(manifest_directory) = std::env::var("CARGO_MANIFEST_DIR")
        && let Some(workspace_root) = find_workspace_root_above(Path::new(&manifest_directory))
    {
        return workspace_root;
    }
    let start_directory =
        std::env::current_dir().expect("the working directory should be readable");
    find_workspace_root_above(&start_directory)
        .expect("no workspace root found above the working directory")
}

/// Walks upward from `start_directory` looking for a `Cargo.toml` declaring
/// `[workspace]`, returning its canonicalized path when possible.
pub fn find_workspace_root_above(start_directory: &Path) -> Option<PathBuf> {
    let mut candidate_directory = Some(start_directory.to_path_buf());
    while let Some(candidate) = candidate_directory {
        let is_workspace_root = std::fs::read_to_string(candidate.join("Cargo.toml"))
            .map(|manifest_text| {
                manifest_text
                    .lines()
                    .any(|line| line.trim() == "[workspace]")
            })
            .unwrap_or(false);
        if is_workspace_root {
            return Some(candidate.canonicalize().unwrap_or(candidate));
        }
        candidate_directory = candidate.parent().map(Path::to_path_buf);
    }
    None
}

/// Extracts `--repository-root PATH` from `arguments`, falling back to
/// `DISPOSABLE_REPOSITORY_ROOT_ENV`.
pub fn take_repository_root_override(arguments: &mut Vec<String>) -> Option<PathBuf> {
    let environment_root = std::env::var(DISPOSABLE_REPOSITORY_ROOT_ENV).ok();
    take_repository_root_override_with_environment(arguments, environment_root.as_deref())
}

pub fn take_repository_root_override_with_environment(
    arguments: &mut Vec<String>,
    environment_override: Option<&str>,
) -> Option<PathBuf> {
    let root_flag_position = arguments
        .iter()
        .position(|argument| argument == "--repository-root");
    if let Some(root_position) = root_flag_position
        && let Some(root_path) = arguments.get(root_position + 1)
    {
        let repository_root = PathBuf::from(root_path);
        arguments.drain(root_position..=root_position + 1);
        return Some(repository_root);
    }
    match environment_override {
        Some(journey_root) if !journey_root.is_empty() => Some(PathBuf::from(journey_root)),
        _ => None,
    }
}

#[cfg(test)]
#[path = "repository_root_tests.rs"]
mod tests;
