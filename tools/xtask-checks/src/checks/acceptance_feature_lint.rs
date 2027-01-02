//! `cargo xtask lint-acceptance-features [--staged]` — lints the acceptance
//! tests with every feature of their crate switched on. The pre-commit hook
//! runs it with `--staged`, and the Sparkle release procedure runs it
//! unconditionally before the version bump merges (issue #2073), for changes
//! that never passed through a local commit.
//!
//! The acceptance journeys sit behind features (serving-acceptance,
//! direct-mlx, performance-measurement and others), so a default-feature
//! pass never type-checks them, and no continuous-integration lane compiles
//! the crate: its journeys need an Apple-silicon graphics processor and
//! installed models. A change in a crate they only consume, such as a new
//! worker event, therefore stopped them compiling unseen twice (issues #2052
//! and #2076).
//!
//! With `--staged`, the pass inspects `astronomical-acceptance`'s forward
//! transitive dependency closure in `cargo metadata` plus external files read
//! via `include_str!` / `include_bytes!`, skipping in milliseconds when staged
//! edits touch only crates outside that closure (such as `xtask`,
//! `astronomical-e2e`, `download-catalog`, or `offline-model-tools`) while
//! failing closed on manifests, lockfiles, toolchain/Clippy settings, or
//! unowned `.rs` files.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

use crate::host_platforms::packages_unbuildable_on_this_host;
use crate::rust_test_selection::{WorkspaceGraph, readers_of, workspace_package_inputs};
use crate::staged_package_scope::staged_paths;
use crate::step_log::{log_line, start_step};
use crate::verify_pushed::is_workspace_wide_compile_input;

pub(crate) const ACCEPTANCE_PACKAGE_NAME: &str = "astronomical-acceptance";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AcceptanceLintMode {
    Unconditional,
    Staged,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AcceptanceStagedDecision {
    Run { reason: String },
    Skip { reason: &'static str },
}

/// The hook's entry point: the lint, unless this host cannot build the
/// acceptance crate.
pub fn run_where_buildable(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    let mode = parse_mode(arguments)?;
    if !host_builds_acceptance_tests(repository_root)? {
        return Ok(());
    }
    run_with_mode(repository_root, mode)
}

pub(crate) fn parse_mode(arguments: &[String]) -> Result<AcceptanceLintMode, String> {
    match arguments {
        [] => Ok(AcceptanceLintMode::Unconditional),
        [flag] if flag == "--staged" => Ok(AcceptanceLintMode::Staged),
        _ => Err("usage: cargo xtask lint-acceptance-features [--staged]".to_owned()),
    }
}

fn run_with_mode(repository_root: &Path, mode: AcceptanceLintMode) -> Result<(), String> {
    if mode == AcceptanceLintMode::Staged
        && let AcceptanceStagedDecision::Skip { reason } =
            staged_decision_for_repository(repository_root)
    {
        log_line(&format!(
            "lint-acceptance-features status=skipped reason={reason}"
        ));
        return Ok(());
    }
    let lint_step = start_step("lint-acceptance-features");
    let lint_status = match acceptance_feature_lint_command(repository_root).status() {
        Ok(lint_status) => lint_status,
        Err(spawn_error) => return Err(format!("cargo could not start: {spawn_error}")),
    };
    if !lint_status.success() {
        lint_step.finish("failed");
        return Err(format!(
            "a feature-gated acceptance test no longer compiles or lints ({lint_status}); the change that broke it may be in a crate the test uses rather than in the test itself"
        ));
    }
    lint_step.finish("success");
    Ok(())
}

fn staged_decision_for_repository(repository_root: &Path) -> AcceptanceStagedDecision {
    let Ok(current_staged_paths) = staged_paths(repository_root) else {
        return AcceptanceStagedDecision::Run {
            reason: "staged-paths-unreadable".to_owned(),
        };
    };
    let Ok((workspace_graph, external_readers)) = workspace_package_inputs(repository_root) else {
        return AcceptanceStagedDecision::Run {
            reason: "workspace-inputs-unreadable".to_owned(),
        };
    };
    should_lint_staged_acceptance(
        &current_staged_paths,
        &workspace_graph,
        &external_readers,
        ACCEPTANCE_PACKAGE_NAME,
    )
}

/// Pure staged gate: runs when any staged file is a workspace-wide compile
/// input, an unowned Rust file, owned by a package in `target_package`'s
/// forward transitive dependency closure, or read by a package in that closure.
pub(crate) fn should_lint_staged_acceptance(
    staged_paths: &[String],
    workspace_graph: &WorkspaceGraph,
    external_readers: &BTreeMap<String, BTreeSet<String>>,
    target_package: &str,
) -> AcceptanceStagedDecision {
    let dependency_closure =
        workspace_graph.with_dependencies(&BTreeSet::from([target_package.to_owned()]));
    if !dependency_closure.contains(target_package) {
        return AcceptanceStagedDecision::Run {
            reason: format!("target-package-missing:{target_package}"),
        };
    }
    for staged_path in staged_paths {
        if is_workspace_wide_compile_input(staged_path) {
            return AcceptanceStagedDecision::Run {
                reason: format!("workspace-wide-input:{staged_path}"),
            };
        }
        let owning_package = workspace_graph.owning_package(staged_path);
        if staged_path.ends_with(".rs") && owning_package.is_none() {
            return AcceptanceStagedDecision::Run {
                reason: format!("unowned-rust-source:{staged_path}"),
            };
        }
        if let Some(package_name) = owning_package
            && dependency_closure.contains(package_name)
        {
            return AcceptanceStagedDecision::Run {
                reason: format!("closure-package:{package_name}"),
            };
        }
        if readers_of(staged_path, external_readers)
            .iter()
            .any(|reader_package| dependency_closure.contains(reader_package))
        {
            return AcceptanceStagedDecision::Run {
                reason: format!("closure-external-reader:{staged_path}"),
            };
        }
    }
    AcceptanceStagedDecision::Skip {
        reason: "staged-changes-outside-acceptance-closure",
    }
}

/// The acceptance crate builds only where its native engines do; on a host
/// that cannot build it (see `host_platforms`) the lint is skipped and says so.
fn host_builds_acceptance_tests(repository_root: &Path) -> Result<bool, String> {
    let packages_left_out = packages_unbuildable_on_this_host(repository_root)?;
    let is_left_out = packages_left_out
        .iter()
        .any(|left_out| left_out == ACCEPTANCE_PACKAGE_NAME);
    if is_left_out {
        log_line(&format!(
            "lint-acceptance-features host={} skipped={ACCEPTANCE_PACKAGE_NAME}",
            std::env::consts::OS
        ));
    }
    Ok(!is_left_out)
}

/// `--all-features` applies to the selected package only, so this is every
/// acceptance feature at once without naming them: a feature added to the
/// crate later is covered with no edit here.
pub(crate) fn acceptance_feature_lint_command(repository_root: &Path) -> Command {
    let mut lint_command = Command::new("cargo");
    lint_command
        .args(["clippy", "--package", ACCEPTANCE_PACKAGE_NAME])
        .args(["--tests", "--all-features"])
        .current_dir(repository_root);
    lint_command
}
