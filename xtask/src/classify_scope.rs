//! `cargo xtask classify-scope` — owns the event-specific CI authority
//! policy so pull-request verification and default-branch `github_actions_cache`
//! publication cannot drift across embedded workflow code. The verdict logic is pure and
//! unit-tested beside this source; the git and environment edges stay thin
//! (issue #1250).

use std::path::Path;
use std::process::Command;

mod changed_part_checks;
mod lane_inputs;

#[cfg(test)]
mod changed_part_checks_tests;

use crate::rust_test_selection::{
    CARGO_CONFIG_PATH, RustTestSelection, paths_that_can_change_tests, rust_lane_requirements,
    rust_test_selection_for, selection_output_value,
};
use crate::verified_tree::{is_tree_already_verified, last_default_branch_run_commit};
use crate::version_only_bump::{VersionBumpTexts, is_version_only_bump};
use changed_part_checks::{ChangedPartChecks, changed_part_checks, publish_changed_part_checks};
use lane_inputs::{
    any_catalog_check_input, any_notices_freshness_input, any_opencode_plugin_check_input,
    any_swift_node_input, is_catalog_only_change, is_opencode_plugin_only_change,
};
pub use lane_inputs::{is_github_actions_cache_input_path, is_static_only_path};
// The tests beside this module check these path rules directly.
#[cfg(test)]
pub use lane_inputs::{
    is_notices_freshness_input_path, is_opencode_plugin_check_input_path, is_swift_node_input_path,
};

const ZERO_GIT_SHA: &str = "0000000000000000000000000000000000000000";

/// Pathspecs mirroring native source-identity ownership plus the Rust
/// toolchain (it participates in the full hosted toolchain environment). Kept
/// in sync with the identity policy in `native-identity`.
const NATIVE_INPUT_PATHSPECS: &[&str] = &[
    "crates/foundation/runtime-integration/build.rs",
    // Kept for transition classification: the path matches the bridge
    // deletion itself, so it keeps the crate's former in-repo name
    // (mlx-c-rust); the live build script now lives in the published
    // mlx-bridge crate outside this repository.
    "crates/mlx-c-rust/build.rs",
    "crates/foundation/native-build-orchestration/src/native_linking.rs",
    "crates/foundation/native-build-orchestration/src/native_store.rs",
    "crates/foundation/native-build-orchestration/src/native_store/manifest.rs",
    "crates/foundation/native-build-orchestration/src/native_compile.rs",
    // The platform module holds both platforms' configure arguments and
    // store products, and the directives module the whole link line; the
    // build slot decides where CMake compiles. Each changes the native build.
    "crates/foundation/native-build-orchestration/src/native_host_platform.rs",
    "crates/foundation/native-build-orchestration/src/native_link_directives.rs",
    "crates/foundation/native-build-orchestration/src/native_store/build_slot.rs",
    "crates/foundation/native-build-orchestration/src/native-build-store-schema-version",
    "crates/foundation/runtime-integration/native",
    "crates/foundation/native-identity/src",
    "third-party/native-dependency-manifest.cmake",
    "third-party/pins",
    "third-party/patches",
    "rust-toolchain.toml",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CiEvent {
    PullRequest,
    Push,
    WorkflowDispatch,
}

impl CiEvent {
    fn from_event_name(event_name: &str) -> Result<Self, String> {
        match event_name {
            "pull_request" => Ok(Self::PullRequest),
            "push" => Ok(Self::Push),
            "workflow_dispatch" => Ok(Self::WorkflowDispatch),
            other => Err(format!("unsupported CI event: {other}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChangeScopeVerdict {
    pub code_changed: bool,
    pub native_inputs_changed: bool,
    pub macos_verification_required: bool,
    pub swift_node_required: bool,
    pub notices_inputs_changed: bool,
    pub catalog_check_required: bool,
    pub opencode_plugin_check_required: bool,
    pub classification: String,
    pub changed_file_count: usize,
}

/// Whether a default-branch push could skip the macOS lanes if its exact tree
/// already passed them, judged from what it changed. Asked first because the other
/// questions cost network calls.
pub fn may_reuse_verified_tree(
    event: CiEvent,
    verdict: &ChangeScopeVerdict,
    changed_paths: &[String],
) -> bool {
    if event != CiEvent::Push || !verdict.macos_verification_required {
        return false;
    }
    // A refusal says why: without it a run that repeated the macOS lanes logged
    // nothing, and a merge that publishes read the same as one whose base moved.
    if verdict.native_inputs_changed {
        eprintln!("[ci-change-scope] verified_tree=not-asked reason=native-inputs-changed");
        return false;
    }
    for changed_path in changed_paths {
        if is_github_actions_cache_input_path(changed_path) {
            eprintln!(
                "[ci-change-scope] verified_tree=not-asked reason=publishes-to-github_actions_cache path={changed_path}"
            );
            return false;
        }
    }
    true
}

/// The verdict for a push whose exact tree already passed every macOS lane on its
/// pull request. Those lanes would only repeat that proof on identical bytes.
pub fn verdict_for_verified_tree(verdict: ChangeScopeVerdict) -> ChangeScopeVerdict {
    ChangeScopeVerdict {
        macos_verification_required: false,
        swift_node_required: false,
        classification: "already_verified_tree".to_owned(),
        ..verdict
    }
}

/// What one change set is, apart from which lanes it opens; it decides the
/// classification name and whether the macOS lanes run.
struct ChangeShape {
    code_changed: bool,
    is_catalog_only: bool,
    is_opencode_plugin_only: bool,
    is_version_only_bump: bool,
    native_inputs_changed: bool,
}

/// The name the classification log gives a change, most specific first.
fn classification_name(change_shape: &ChangeShape) -> &'static str {
    if !change_shape.code_changed {
        "static_only"
    } else if change_shape.is_catalog_only {
        "catalog_only"
    } else if change_shape.is_opencode_plugin_only {
        "opencode_plugin_only"
    } else if change_shape.is_version_only_bump {
        "version_only_bump"
    } else if change_shape.native_inputs_changed {
        "native_inputs"
    } else {
        "code_or_build"
    }
}

/// The pure verdict: identical inputs give identical outputs, no environment
/// access. PRs and pushes (PR merges) both gate on code changes; static-only
/// changes still skip, and `verdict_for_verified_tree` narrows a push further.
///
/// `is_version_only_bump` is a content proof made by the git edge (see
/// `version_only_bump`), never a path guess: a proven bump is identical to
/// the commit main already verified apart from the version string, so the
/// macOS lanes would only re-prove it.
pub fn classify_change_scope(
    event: CiEvent,
    changed_paths: &[String],
    native_inputs_changed: bool,
    is_version_only_bump: bool,
) -> ChangeScopeVerdict {
    match event {
        CiEvent::WorkflowDispatch => ChangeScopeVerdict {
            code_changed: true,
            native_inputs_changed: false,
            macos_verification_required: true,
            swift_node_required: true,
            notices_inputs_changed: true,
            catalog_check_required: true,
            opencode_plugin_check_required: true,
            classification: "manual_run".to_owned(),
            changed_file_count: 0,
        },
        CiEvent::PullRequest => {
            classify_changed_paths(changed_paths, native_inputs_changed, is_version_only_bump)
        }
        CiEvent::Push => with_swift_lane_on_every_full_run(classify_changed_paths(
            changed_paths,
            native_inputs_changed,
            is_version_only_bump,
        )),
    }
}

/// A full default-branch run keeps the Swift lane even with no Swift input changed,
/// because only that run saves its `github_actions_cache` entries and the run's record
/// tells later merges that every entry is current. Without this, seven quiet days evict
/// the SwiftPM entries while the record still says otherwise. `verdict_for_verified_tree` still skips it on a merge.
fn with_swift_lane_on_every_full_run(verdict: ChangeScopeVerdict) -> ChangeScopeVerdict {
    ChangeScopeVerdict {
        swift_node_required: verdict.macos_verification_required,
        ..verdict
    }
}

fn classify_changed_paths(
    changed_paths: &[String],
    native_inputs_changed: bool,
    is_version_only_bump: bool,
) -> ChangeScopeVerdict {
    let change_shape = ChangeShape {
        code_changed: changed_paths
            .iter()
            .any(|changed_path| !is_static_only_path(changed_path)),
        is_catalog_only: is_catalog_only_change(changed_paths),
        is_opencode_plugin_only: is_opencode_plugin_only_change(changed_paths),
        is_version_only_bump,
        native_inputs_changed,
    };
    let needs_macos_lanes = change_shape.code_changed
        && !change_shape.is_version_only_bump
        && !change_shape.is_catalog_only
        && !change_shape.is_opencode_plugin_only;
    ChangeScopeVerdict {
        code_changed: change_shape.code_changed,
        native_inputs_changed,
        macos_verification_required: needs_macos_lanes,
        swift_node_required: needs_macos_lanes && any_swift_node_input(changed_paths),
        notices_inputs_changed: any_notices_freshness_input(changed_paths),
        catalog_check_required: any_catalog_check_input(changed_paths),
        opencode_plugin_check_required: any_opencode_plugin_check_input(changed_paths),
        classification: classification_name(&change_shape).to_owned(),
        changed_file_count: changed_paths.len(),
    }
}

/// Fail-safe verdict for an unresolvable change range (fresh history, forced
/// pushes): verify everything, publish the `github_actions_cache`, and label the run so the gap
/// is visible in the classification log. Every flag is forced true — the
/// range is unknown, so no gate may stay closed by accident.
pub(crate) fn fail_safe_verdict() -> ChangeScopeVerdict {
    ChangeScopeVerdict {
        code_changed: true,
        native_inputs_changed: true,
        macos_verification_required: true,
        swift_node_required: true,
        notices_inputs_changed: true,
        catalog_check_required: true,
        opencode_plugin_check_required: true,
        classification: "unknown_history".to_owned(),
        changed_file_count: 0,
    }
}

pub fn run(repository_root: &Path) -> Result<(), String> {
    let started_at = std::time::Instant::now();
    let event_name = require_environment_value("EVENT_NAME")?;
    let github_output_path = require_environment_value("GITHUB_OUTPUT")?;
    let event = CiEvent::from_event_name(&event_name)?;

    eprintln!("[ci-change-scope] status=start event={event_name}");

    let (verdict, rust_test_selection, part_checks) = match event {
        CiEvent::WorkflowDispatch => (
            classify_change_scope(event, &[], false, false),
            every_rust_test("manual run"),
            ChangedPartChecks::every(),
        ),
        CiEvent::PullRequest | CiEvent::Push => {
            let (base_sha, head_sha) = match event {
                CiEvent::PullRequest => (
                    optional_environment_value("PULL_REQUEST_BASE_SHA"),
                    optional_environment_value("PULL_REQUEST_HEAD_SHA"),
                ),
                _ => (
                    optional_environment_value("PUSH_BEFORE_SHA"),
                    optional_environment_value("CURRENT_SHA"),
                ),
            };
            match resolve_verdict_from_history(repository_root, event, base_sha, head_sha) {
                Some(history_verdict) => history_verdict,
                None => (
                    fail_safe_verdict(),
                    every_rust_test("unknown history"),
                    ChangedPartChecks::every(),
                ),
            }
        }
    };

    publish_verdict(&github_output_path, &event_name, &verdict, started_at);
    publish_rust_test_selection(&github_output_path, &verdict, &rust_test_selection);
    publish_changed_part_checks(&github_output_path, part_checks);
    Ok(())
}

type HistoryVerdict = Option<(ChangeScopeVerdict, RustTestSelection, ChangedPartChecks)>;

fn every_rust_test(reason: &str) -> RustTestSelection {
    RustTestSelection::All {
        reason: reason.to_owned(),
    }
}

/// Only a pull request is narrowed: the default branch keeps the full run
/// that proves the whole tree, and a pull request the macOS lanes skip has
/// nothing to narrow.
fn rust_test_selection_for_event(
    repository_root: &Path,
    event: CiEvent,
    verdict: &ChangeScopeVerdict,
    changed_paths: &[String],
) -> RustTestSelection {
    if event != CiEvent::PullRequest || !verdict.macos_verification_required {
        return every_rust_test("not a pull request the macOS lanes verify");
    }
    rust_test_selection_for(
        repository_root,
        changed_paths,
        verdict.native_inputs_changed,
    )
}

fn resolve_verdict_from_history(
    repository_root: &Path,
    event: CiEvent,
    base_sha: Option<String>,
    head_sha: Option<String>,
) -> HistoryVerdict {
    let (base_sha, head_sha) = measured_range(repository_root, event, base_sha, head_sha)?;
    let changed_paths = changed_paths_between(repository_root, &base_sha, &head_sha)?;
    let native_inputs_changed =
        native_inputs_changed_between(repository_root, &base_sha, &head_sha)?;
    let is_version_only_bump =
        version_only_bump_between(repository_root, &base_sha, &head_sha, &changed_paths);
    let verdict = classify_change_scope(
        CiEvent::PullRequest,
        &changed_paths,
        native_inputs_changed,
        is_version_only_bump,
    );
    let selection_paths = paths_that_can_change_tests(
        repository_root,
        &changed_paths,
        file_text_at(repository_root, &base_sha, CARGO_CONFIG_PATH),
        file_text_at(repository_root, &head_sha, CARGO_CONFIG_PATH),
    );
    let rust_test_selection =
        rust_test_selection_for_event(repository_root, event, &verdict, &selection_paths);
    let verdict =
        reuse_verified_tree_when_proven(repository_root, event, verdict, &changed_paths, &head_sha);
    // After the reuse decision: a tree that already passed skips these too.
    let part_checks = changed_part_checks(
        &changed_paths,
        native_inputs_changed,
        verdict.macos_verification_required,
    );
    Some((verdict, rust_test_selection, part_checks))
}

/// The two commits a change is measured between, or `None` when either is
/// missing from this history, so the caller falls back to verifying everything.
fn measured_range(
    repository_root: &Path,
    event: CiEvent,
    base_sha: Option<String>,
    head_sha: Option<String>,
) -> Option<(String, String)> {
    let base_sha = base_sha?;
    let head_sha = head_sha?;
    if base_sha == ZERO_GIT_SHA {
        return None;
    }
    if !commit_exists(repository_root, &base_sha) || !commit_exists(repository_root, &head_sha) {
        return None;
    }
    let comparison_base_sha = comparison_base(repository_root, event, &base_sha, &head_sha)?;
    Some((comparison_base_sha, head_sha))
}

/// The commit a change is measured from. A push is measured from the commit
/// before it. A pull request is measured from where its branch left the base
/// branch, not from the base branch's tip: against the tip, a branch that is
/// behind counts everything the base branch gained since as its own change.
/// One such pull request changed 10 files and was classified as 50, among
/// them xtask, the lockfile and this workflow, so every lane ran and every
/// test was selected. What a pull request's run tests is the merge of the
/// two, and the branch's own commits are exactly what that merge adds to the
/// base branch.
fn comparison_base(
    repository_root: &Path,
    event: CiEvent,
    base_sha: &str,
    head_sha: &str,
) -> Option<String> {
    if event != CiEvent::PullRequest {
        return Some(base_sha.to_owned());
    }
    let git_output = Command::new("git")
        .arg("-C")
        .arg(repository_root)
        .args(["merge-base", base_sha, head_sha])
        .output()
        .ok()?;
    if !git_output.status.success() {
        return None;
    }
    let merge_base_sha = String::from_utf8_lossy(&git_output.stdout)
        .trim()
        .to_owned();
    if merge_base_sha.is_empty() {
        None
    } else {
        Some(merge_base_sha)
    }
}

fn reuse_verified_tree_when_proven(
    repository_root: &Path,
    event: CiEvent,
    verdict: ChangeScopeVerdict,
    changed_paths: &[String],
    head_sha: &str,
) -> ChangeScopeVerdict {
    if may_reuse_verified_tree(event, &verdict, changed_paths)
        && is_tree_already_verified(repository_root, head_sha)
        && are_default_branch_github_actions_caches_current(repository_root, head_sha)
    {
        return verdict_for_verified_tree(verdict);
    }
    verdict
}

/// Whether the last default-branch run that really ran the macOS lanes published
/// entries of the `github_actions_cache` for this commit's inputs. The range starts at that run rather than the
/// last push, because a push that skipped those lanes published nothing: a version
/// bump changes `Cargo.lock` and skips them, and the merge after it must publish.
fn are_default_branch_github_actions_caches_current(
    repository_root: &Path,
    head_sha: &str,
) -> bool {
    let Some(last_run_commit) = last_default_branch_run_commit() else {
        return false;
    };
    let is_current = commit_exists(repository_root, &last_run_commit)
        && !has_github_actions_cache_input_change(repository_root, &last_run_commit, head_sha);
    eprintln!("[ci-change-scope] default_branch_caches_current={is_current}");
    is_current
}

/// Anything unreadable counts as a change, which only costs a full run.
fn has_github_actions_cache_input_change(
    repository_root: &Path,
    base_sha: &str,
    head_sha: &str,
) -> bool {
    let Some(changed_paths) = changed_paths_between(repository_root, base_sha, head_sha) else {
        return true;
    };
    for changed_path in &changed_paths {
        if is_github_actions_cache_input_path(changed_path) {
            return true;
        }
    }
    native_inputs_changed_between(repository_root, base_sha, head_sha) != Some(false)
}

/// Reads the base and head texts a version bump rewrites and asks the pure
/// proof. The files are read only when both appear in the diff, and any read
/// failure answers false: when the proof cannot be made, verify everything.
fn version_only_bump_between(
    repository_root: &Path,
    base_sha: &str,
    head_sha: &str,
    changed_paths: &[String],
) -> bool {
    if !changed_paths
        .iter()
        .any(|changed_path| changed_path == "Cargo.toml")
        || !changed_paths
            .iter()
            .any(|changed_path| changed_path == "Cargo.lock")
    {
        return false;
    }
    let Some(base_manifest) = file_text_at(repository_root, base_sha, "Cargo.toml") else {
        return false;
    };
    let Some(head_manifest) = file_text_at(repository_root, head_sha, "Cargo.toml") else {
        return false;
    };
    let Some(base_lockfile) = file_text_at(repository_root, base_sha, "Cargo.lock") else {
        return false;
    };
    let Some(head_lockfile) = file_text_at(repository_root, head_sha, "Cargo.lock") else {
        return false;
    };
    is_version_only_bump(
        changed_paths,
        &VersionBumpTexts {
            base_manifest: &base_manifest,
            head_manifest: &head_manifest,
            base_lockfile: &base_lockfile,
            head_lockfile: &head_lockfile,
        },
    )
}

fn file_text_at(repository_root: &Path, commit_sha: &str, file_path: &str) -> Option<String> {
    let git_output = Command::new("git")
        .arg("-C")
        .arg(repository_root)
        .args(["show", &format!("{commit_sha}:{file_path}")])
        .output()
        .ok()?;
    if !git_output.status.success() {
        return None;
    }
    String::from_utf8(git_output.stdout).ok()
}

fn commit_exists(repository_root: &Path, commit_sha: &str) -> bool {
    Command::new("git")
        .arg("-C")
        .arg(repository_root)
        .args(["cat-file", "-e", &format!("{commit_sha}^{{commit}}")])
        .output()
        .map(|git_output| git_output.status.success())
        .unwrap_or(false)
}

fn changed_paths_between(
    repository_root: &Path,
    base_sha: &str,
    head_sha: &str,
) -> Option<Vec<String>> {
    let git_output = Command::new("git")
        .arg("-C")
        .arg(repository_root)
        .args(["diff", "--name-only", "--no-renames", base_sha, head_sha])
        .output()
        .ok()?;
    if !git_output.status.success() {
        return None;
    }
    Some(
        String::from_utf8_lossy(&git_output.stdout)
            .lines()
            .filter(|line| !line.is_empty())
            .map(str::to_owned)
            .collect(),
    )
}

fn native_inputs_changed_between(
    repository_root: &Path,
    base_sha: &str,
    head_sha: &str,
) -> Option<bool> {
    let git_status = Command::new("git")
        .arg("-C")
        .arg(repository_root)
        .args(["diff", "--quiet", "--no-renames", base_sha, head_sha, "--"])
        .args(NATIVE_INPUT_PATHSPECS)
        .status()
        .ok()?;
    let exit_code = git_status.code();
    match exit_code {
        Some(0) => Some(false),
        Some(1) => Some(true),
        _ => None,
    }
}

fn publish_verdict(
    github_output_path: &str,
    event_name: &str,
    verdict: &ChangeScopeVerdict,
    started_at: std::time::Instant,
) {
    let mut github_output = std::fs::OpenOptions::new()
        .append(true)
        .open(github_output_path)
        .expect("GITHUB_OUTPUT should be appendable");
    use std::io::Write;
    writeln!(github_output, "code_changed={}", verdict.code_changed).unwrap();
    writeln!(
        github_output,
        "native_inputs_changed={}",
        verdict.native_inputs_changed
    )
    .unwrap();
    writeln!(
        github_output,
        "macos_verification_required={}",
        verdict.macos_verification_required
    )
    .unwrap();
    writeln!(
        github_output,
        "swift_node_required={}",
        verdict.swift_node_required
    )
    .unwrap();
    writeln!(
        github_output,
        "notices_inputs_changed={}",
        verdict.notices_inputs_changed
    )
    .unwrap();
    writeln!(
        github_output,
        "catalog_check_required={}",
        verdict.catalog_check_required
    )
    .unwrap();
    writeln!(
        github_output,
        "opencode_plugin_check_required={}",
        verdict.opencode_plugin_check_required
    )
    .unwrap();
    eprintln!(
        "[ci-change-scope] status=complete event={event_name} classification={} changed_files={} code_changed={} native_inputs_changed={} macos_verification_required={} notices_inputs_changed={} catalog_check_required={} opencode_plugin_check_required={} elapsed_seconds={}",
        verdict.classification,
        verdict.changed_file_count,
        verdict.code_changed,
        verdict.native_inputs_changed,
        verdict.macos_verification_required,
        verdict.notices_inputs_changed,
        verdict.catalog_check_required,
        verdict.opencode_plugin_check_required,
        started_at.elapsed().as_secs()
    );
}

/// Publishes the selection and the macOS Rust lanes it needs. A pull request
/// that ran only some packages is never recorded as a verified tree (see
/// `record-verified-work`), so its merge runs every lane on the default branch.
fn publish_rust_test_selection(
    github_output_path: &str,
    verdict: &ChangeScopeVerdict,
    rust_test_selection: &RustTestSelection,
) {
    let lane_requirements =
        rust_lane_requirements(verdict.macos_verification_required, rust_test_selection);
    let selection_value = selection_output_value(rust_test_selection);
    let mut github_output = std::fs::OpenOptions::new()
        .append(true)
        .open(github_output_path)
        .expect("GITHUB_OUTPUT should be appendable");
    use std::io::Write;
    writeln!(github_output, "rust_test_selection={selection_value}").unwrap();
    writeln!(
        github_output,
        "rust_core_required={}",
        lane_requirements.rust_core
    )
    .unwrap();
    writeln!(
        github_output,
        "rest_contracts_required={}",
        lane_requirements.rest_contracts
    )
    .unwrap();
    writeln!(
        github_output,
        "e2e_journeys_required={}",
        lane_requirements.e2e_journeys
    )
    .unwrap();
    let selection_reason = match rust_test_selection {
        RustTestSelection::All { reason } => reason.as_str(),
        RustTestSelection::Packages(_) => "affected packages",
    };
    eprintln!(
        "[ci-change-scope] rust_test_selection={selection_value} reason=\"{selection_reason}\" rust_core_required={} rest_contracts_required={} e2e_journeys_required={}",
        lane_requirements.rust_core,
        lane_requirements.rest_contracts,
        lane_requirements.e2e_journeys
    );
}

fn require_environment_value(variable_name: &str) -> Result<String, String> {
    optional_environment_value(variable_name).ok_or_else(|| format!("{variable_name} is required"))
}

fn optional_environment_value(variable_name: &str) -> Option<String> {
    std::env::var(variable_name)
        .ok()
        .filter(|value| !value.is_empty())
}
