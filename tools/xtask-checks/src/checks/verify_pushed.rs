//! `cargo xtask verify-pushed` — verifies that every Rust target affected by
//! the commits being pushed compiles and lints cleanly before `.githooks/pre-push`
//! spends a GitHub Actions run.
//!
//! Running `cargo check --workspace --all-targets` (`cargo verify`) right after
//! `.githooks/pre-commit`'s `cargo clippy` pass forced Cargo to recompile the
//! entire 65-crate workspace from scratch because `clippy-driver`
//! (`RUSTC_WORKSPACE_WRAPPER`) and plain `rustc` produce distinct `.rmeta`
//! hashes in `target/debug/deps`. `verify-pushed` eliminates that double-compile
//! in two ways without weakening compile coverage:
//! 1. It runs `cargo clippy --all-targets` through the exact command builder
//!    `function-length-budget` uses, sharing 100% of `pre-commit`'s warm
//!    `clippy-driver` artifacts.
//! 2. It widens changed files ahead of `origin/main` across the workspace's
//!    reverse dependency graph (`WorkspaceGraph::with_dependents`) plus
//!    `include_str!` / `include_bytes!` external readers, checking only the
//!    packages that can break and failing closed to `--workspace` whenever any
//!    manifest, lockfile, Cargo/Clippy/toolchain config, native build input, or
//!    unplaced path changed.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;

use crate::classify_scope::{is_native_input_path, is_static_only_path};
use crate::function_length_budget::function_length_clippy_command;
use crate::host_platforms::packages_unbuildable_on_this_host;
use crate::pre_push_plan::{PrePushPathsOutcome, pre_push_paths_ahead_of_origin_main};
use crate::rust_test_selection::{
    WorkspaceGraph, is_beneath_one_of, readers_of, workspace_package_inputs,
};
use crate::staged_package_scope::ClippyScope;
use crate::step_log::{log_line, start_step};

/// Repository folders outside Cargo packages that `rustc` never reads unless a
/// Rust file embeds them via `include_str!` / `include_bytes!` (which
/// `external_readers` checks before consulting this list).
const NON_RUST_COMPILE_FOLDERS: &[&str] = &[
    "apps/thin-talk",
    "apps/astronomical-menu",
    "integrations/opencode",
    "registry/release_speed",
    ".github",
    ".githooks",
    ".agents",
];

/// Root metadata and ratchet files that no Rust crate embeds at compile time.
const NON_RUST_ROOT_FILES: &[&str] = &[
    "crap-baseline.json",
    "crap-admissions.json",
    ".cargo-crap.toml",
    "duplication-baseline.json",
    "tier-pyramid-baseline.json",
    ".node-version",
    ".gitignore",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum VerifyPushedScope {
    Skip { reason: String },
    Packages(Vec<String>),
    Workspace { reason: String },
}

pub fn run(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    if !arguments.is_empty() {
        return Err(
            "usage: cargo xtask verify-pushed (reads git pre-push lines on stdin)".to_owned(),
        );
    }
    let mut pre_push_stdin = String::new();
    std::io::stdin()
        .read_to_string(&mut pre_push_stdin)
        .map_err(|error| {
            format!("[verify-pushed] status=failed reason=stdin-read error={error}")
        })?;
    run_with_stdin(repository_root, &pre_push_stdin)
}

pub fn run_with_stdin(repository_root: &Path, pre_push_stdin: &str) -> Result<(), String> {
    let packages_left_out = packages_unbuildable_on_this_host(repository_root)?;
    let scope =
        resolve_repository_verify_scope(repository_root, pre_push_stdin, &packages_left_out);
    execute_verify_scope(repository_root, scope, &packages_left_out)
}

fn resolve_repository_verify_scope(
    repository_root: &Path,
    pre_push_stdin: &str,
    packages_left_out: &[String],
) -> VerifyPushedScope {
    match pre_push_paths_ahead_of_origin_main(repository_root, pre_push_stdin) {
        PrePushPathsOutcome::Unknown => VerifyPushedScope::Workspace {
            reason: "push-range-unresolved".to_owned(),
        },
        PrePushPathsOutcome::NoCommitsAhead => VerifyPushedScope::Skip {
            reason: "no-commits-ahead-of-origin-main".to_owned(),
        },
        PrePushPathsOutcome::Ahead(changed_paths) => {
            match workspace_package_inputs(repository_root) {
                Ok((workspace_graph, external_readers)) => select_verify_pushed_scope(
                    &changed_paths,
                    &workspace_graph,
                    &external_readers,
                    packages_left_out,
                ),
                Err(metadata_error) => VerifyPushedScope::Workspace {
                    reason: format!("workspace-inputs-unreadable ({metadata_error})"),
                },
            }
        }
    }
}

fn execute_verify_scope(
    repository_root: &Path,
    scope: VerifyPushedScope,
    packages_left_out: &[String],
) -> Result<(), String> {
    let clippy_scope = match scope {
        VerifyPushedScope::Skip { reason } => {
            log_line(&format!("verify-pushed status=skipped reason={reason}"));
            return Ok(());
        }
        VerifyPushedScope::Packages(package_names) => {
            log_line(&format!(
                "verify-pushed scope=packages count={} packages={}",
                package_names.len(),
                package_names.join(",")
            ));
            ClippyScope::Packages(package_names)
        }
        VerifyPushedScope::Workspace { reason } => {
            log_line(&format!("verify-pushed scope=workspace reason={reason}"));
            ClippyScope::Workspace
        }
    };
    let verify_step = start_step("verify-pushed");
    let verify_status =
        function_length_clippy_command(repository_root, &clippy_scope, packages_left_out)
            .status()
            .map_err(|spawn_error| format!("cargo could not start: {spawn_error}"))?;
    if !verify_status.success() {
        verify_step.finish("failed");
        return Err(format!(
            "pushed Rust targets failed compilation or lint verification ({verify_status})"
        ));
    }
    verify_step.finish("success");
    Ok(())
}

/// Pure impact selector for `.githooks/pre-push`. Any manifest, lockfile,
/// toolchain/Cargo/Clippy setting, native build input, unowned `.rs` file, or
/// unplaced path fails closed to `VerifyPushedScope::Workspace`.
pub(crate) fn select_verify_pushed_scope(
    changed_paths: &[String],
    workspace_graph: &WorkspaceGraph,
    external_readers: &BTreeMap<String, BTreeSet<String>>,
    packages_left_out: &[String],
) -> VerifyPushedScope {
    if changed_paths.is_empty() {
        return VerifyPushedScope::Workspace {
            reason: "empty-changed-paths".to_owned(),
        };
    }
    let mut seed_package_names = BTreeSet::new();
    for changed_path in changed_paths {
        if let Some(global_reason) = workspace_wide_compile_reason(changed_path, workspace_graph) {
            return VerifyPushedScope::Workspace {
                reason: global_reason,
            };
        }
        let mut path_packages = readers_of(changed_path, external_readers);
        if let Some(owning_package) = workspace_graph.owning_package(changed_path) {
            path_packages.insert(owning_package.to_owned());
        }
        if !path_packages.is_empty() {
            seed_package_names.extend(path_packages);
            continue;
        }
        if !is_known_non_rust_compile_path(changed_path) {
            return VerifyPushedScope::Workspace {
                reason: format!("unplaced-path:{changed_path}"),
            };
        }
    }
    let buildable_affected_packages: Vec<String> = workspace_graph
        .with_dependents(&seed_package_names)
        .into_iter()
        .filter(|package_name| !packages_left_out.contains(package_name))
        .collect();
    if buildable_affected_packages.is_empty() {
        VerifyPushedScope::Skip {
            reason: "no-buildable-rust-packages-affected".to_owned(),
        }
    } else {
        VerifyPushedScope::Packages(buildable_affected_packages)
    }
}

/// Shared predicate for manifests, lockfiles, compiler/lint settings, and
/// native build inputs that can alter feature unification or lint behavior
/// across every workspace package.
pub(crate) fn is_workspace_wide_compile_input(changed_path: &str) -> bool {
    changed_path == "Cargo.toml"
        || changed_path.ends_with("/Cargo.toml")
        || changed_path == "Cargo.lock"
        || changed_path == "clippy.toml"
        || changed_path == "rust-toolchain"
        || changed_path == "rust-toolchain.toml"
        || changed_path.starts_with(".cargo/")
        || changed_path.starts_with("third-party/")
        || is_native_input_path(changed_path)
}

fn workspace_wide_compile_reason(
    changed_path: &str,
    workspace_graph: &WorkspaceGraph,
) -> Option<String> {
    if is_workspace_wide_compile_input(changed_path) {
        return Some(format!("workspace-wide-input:{changed_path}"));
    }
    if changed_path.ends_with(".rs") && workspace_graph.owning_package(changed_path).is_none() {
        return Some(format!("unowned-rust-source:{changed_path}"));
    }
    None
}

fn is_known_non_rust_compile_path(changed_path: &str) -> bool {
    is_static_only_path(changed_path)
        || NON_RUST_ROOT_FILES.contains(&changed_path)
        || is_beneath_one_of(changed_path, NON_RUST_COMPILE_FOLDERS)
}
