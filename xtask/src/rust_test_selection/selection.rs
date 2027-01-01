//! Which Rust test packages a pull request needs, from the paths it changed.
//!
//! The rule is fail-safe: a path is either placed (it belongs to a package,
//! a package reads it, or it is known not to reach Rust) or it selects every
//! package. Placed packages are widened to everything that depends on them,
//! then narrowed to the packages the macOS lanes test.

use std::collections::{BTreeMap, BTreeSet};

use super::external_reads::is_same_or_beneath;
use super::workspace_graph::WorkspaceGraph;
use crate::classify_scope::{is_static_only_path, lockfile_change_reaches};

/// The Swift and web apps: no Rust package lives here, and a file here
/// reaches Rust only when a package reads it, which the readers map shows.
const NON_RUST_APPLICATION_FOLDERS: &[&str] = &["apps/thin-talk", "apps/astronomical-menu"];

/// Data only xtask reads: the release speed ledgers and the reference set
/// they are measured from. No package of the macOS Rust lanes opens them, so
/// a ledger beside a code change adds nothing to the selection; xtask's
/// ledger tests run on the Linux contracts lane (`release_speed_check_required`).
/// Left unplaced, a pull request that only recorded a release's speed
/// compiled and ran the whole workspace.
const XTASK_ONLY_DATA_FOLDERS: &[&str] = &["registry/release_speed"];

/// What a pull request's Rust tests must cover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RustTestSelection {
    /// Every package; `reason` names the path or condition that required it.
    All { reason: String },
    /// Only these packages, possibly none.
    Packages(BTreeSet<String>),
}

/// What one changed path asks for.
#[derive(Debug, PartialEq, Eq)]
enum PathEffect {
    Packages(BTreeSet<String>),
    Ignored,
    Everything,
}

/// Selects the packages of `lane_package_names` that `changed_paths` can
/// affect. `external_readers` maps a path outside the packages to the
/// packages that read it. When `Cargo.lock` changed, `base_lockfile_text` and
/// `head_lockfile_text` let `lockfile_change_reaches` narrow the lockfile edit
/// to the packages whose locked dependency closure actually changed.
pub(crate) fn select_rust_tests(
    changed_paths: &[String],
    workspace_graph: &WorkspaceGraph,
    external_readers: &BTreeMap<String, BTreeSet<String>>,
    lane_package_names: &BTreeSet<String>,
    native_inputs_changed: bool,
    base_lockfile_text: Option<&str>,
    head_lockfile_text: Option<&str>,
) -> RustTestSelection {
    if native_inputs_changed {
        return RustTestSelection::All {
            reason: "native inputs changed".to_owned(),
        };
    }
    let mut seed_package_names = BTreeSet::new();
    for changed_path in changed_paths {
        match path_effect(
            changed_path,
            workspace_graph,
            external_readers,
            base_lockfile_text,
            head_lockfile_text,
        ) {
            PathEffect::Packages(package_names) => seed_package_names.extend(package_names),
            PathEffect::Ignored => {}
            PathEffect::Everything => {
                return RustTestSelection::All {
                    reason: format!("unplaced path {changed_path}"),
                };
            }
        }
    }
    let affected_package_names = workspace_graph.with_dependents(&seed_package_names);
    RustTestSelection::Packages(
        affected_package_names
            .intersection(lane_package_names)
            .cloned()
            .collect(),
    )
}

fn path_effect(
    changed_path: &str,
    workspace_graph: &WorkspaceGraph,
    external_readers: &BTreeMap<String, BTreeSet<String>>,
    base_lockfile_text: Option<&str>,
    head_lockfile_text: Option<&str>,
) -> PathEffect {
    if is_workspace_wide_setting(changed_path) {
        return PathEffect::Everything;
    }
    if changed_path == "Cargo.lock" {
        return lockfile_path_effect(workspace_graph, base_lockfile_text, head_lockfile_text);
    }
    let mut package_names = readers_of(changed_path, external_readers);
    if let Some(owning_package) = workspace_graph.owning_package(changed_path) {
        package_names.insert(owning_package.to_owned());
    }
    if !package_names.is_empty() {
        return PathEffect::Packages(package_names);
    }
    if is_ignored_non_rust_path(changed_path) {
        return PathEffect::Ignored;
    }
    PathEffect::Everything
}

fn is_ignored_non_rust_path(changed_path: &str) -> bool {
    is_static_only_path(changed_path)
        || is_ci_contract_only_github_path(changed_path)
        || is_beneath_one_of(changed_path, NON_RUST_APPLICATION_FOLDERS)
        || is_beneath_one_of(changed_path, XTASK_ONLY_DATA_FOLDERS)
}

/// Non-`ci.yml` workflows, PR policy scripts, and nightly report templates are
/// checked by `config-contracts` on Ubuntu and cannot affect macOS product test
/// binaries. `.github/workflows/ci.yml` and `.github/actions/` stay unplaced so
/// changes to the main CI pipeline still exercise `macOS build`.
fn is_ci_contract_only_github_path(changed_path: &str) -> bool {
    (changed_path.starts_with(".github/workflows/") && changed_path != ".github/workflows/ci.yml")
        || changed_path.starts_with(".github/scripts/")
        || changed_path.starts_with(".github/nightly-reports/")
}

/// Narrows a `Cargo.lock` edit to the workspace packages whose transitive
/// locked dependency entries changed. Unreadable lockfiles fail safe to
/// `PathEffect::Everything`.
fn lockfile_path_effect(
    workspace_graph: &WorkspaceGraph,
    base_lockfile_text: Option<&str>,
    head_lockfile_text: Option<&str>,
) -> PathEffect {
    if base_lockfile_text.is_none() || head_lockfile_text.is_none() {
        return PathEffect::Everything;
    }
    let reached_packages: BTreeSet<String> = workspace_graph
        .packages
        .keys()
        .filter(|package_name| {
            lockfile_change_reaches(base_lockfile_text, head_lockfile_text, package_name)
        })
        .cloned()
        .collect();
    if reached_packages.is_empty() {
        PathEffect::Ignored
    } else {
        PathEffect::Packages(reached_packages)
    }
}

/// Workspace-wide manifest, toolchain, and cargo settings reach every package,
/// so they select everything. Member manifests (`<member>/Cargo.toml`) are
/// placed on their owning package and widened via `with_dependents`, while
/// deleted member manifests fall through as unplaced to select everything.
/// `Cargo.lock` is narrowed via `lockfile_change_reaches`. An edit to
/// `.cargo/config.toml` that touches only comments or aliases no lane runs
/// never arrives here: the classifier takes it out first
/// (`paths_that_can_change_tests`).
fn is_workspace_wide_setting(changed_path: &str) -> bool {
    changed_path == "Cargo.toml"
        || changed_path == "rust-toolchain.toml"
        || changed_path.starts_with(".cargo/")
}

/// Packages that read `changed_path`, or a folder holding it, or a file
/// beneath it when the changed path is itself a folder.
pub(crate) fn readers_of(
    changed_path: &str,
    external_readers: &BTreeMap<String, BTreeSet<String>>,
) -> BTreeSet<String> {
    let mut reader_names = BTreeSet::new();
    for (read_path, package_names) in external_readers {
        if is_same_or_beneath(changed_path, read_path)
            || is_same_or_beneath(read_path, changed_path)
        {
            reader_names.extend(package_names.iter().cloned());
        }
    }
    reader_names
}

pub(crate) fn is_beneath_one_of(changed_path: &str, folders: &[&str]) -> bool {
    for folder in folders {
        if is_same_or_beneath(changed_path, folder) {
            return true;
        }
    }
    false
}
