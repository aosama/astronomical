//! Test impact selection for the macOS Rust lanes: a pull request compiles
//! and runs the tests of the packages it can affect, not the whole workspace.
//!
//! Test binaries are executables, which sccache cannot store, so every run
//! compiled every package's tests from source: 149 of the macOS build's 280
//! compiler-seconds before this, for a change that touched one crate or only
//! the Swift apps. The default branch still runs everything; only pull
//! requests are narrowed, and anything the selection cannot place selects
//! everything (see `selection`).
//!
//! The classifier answers `all`, `none` or a space-separated package list
//! (`rust_test_selection`). The macOS build passes that answer to
//! `cargo xtask selected-cargo ALIAS`, which runs the alias with its packages
//! and test targets narrowed to the selection.

mod cargo_config_edit;
mod external_reads;
mod narrowed_alias;
mod package_slicing;
mod selection;
mod workspace_graph;

#[cfg(test)]
mod cargo_config_edit_tests;
#[cfg(test)]
mod external_reads_tests;
#[cfg(test)]
mod narrowed_alias_tests;
#[cfg(test)]
mod package_slicing_tests;
#[cfg(test)]
mod selection_tests;
#[cfg(test)]
pub(crate) mod workspace_graph_tests;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

pub(crate) use narrowed_alias::{alias_arguments, narrowed_alias_arguments, whole_alias_arguments};
use package_slicing::{PackageSlice, slice_packages_by_weight};
pub use selection::{RustTestSelection, is_beneath_one_of, readers_of, select_rust_tests};
pub use workspace_graph::WorkspaceGraph;

/// The package whose `rest_api_tests` target the REST lane runs.
const REST_CONTRACTS_PACKAGE: &str = "astronomical-daemon";
/// The package whose `e2e` target the end-to-end lane runs.
const E2E_JOURNEYS_PACKAGE: &str = "astronomical-e2e";
/// Integration test target names compiled for `integration.tar.zst`.
const INTEGRATION_ARCHIVE_TARGETS: &[&str] = &["integration_tests", "hardware_journeys"];

/// Which macOS Rust lanes a run needs, from the classifier's verdict and the
/// selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RustLaneRequirements {
    /// The macOS build and the unit and integration lanes that use its archive.
    pub rust_core: bool,
    pub integration_contracts: bool,
    pub rest_contracts: bool,
    pub e2e_journeys: bool,
    pub unit_slice_2: bool,
}

pub(crate) fn rust_lane_requirements_for(
    repository_root: &Path,
    macos_verification_required: bool,
    rust_test_selection: &RustTestSelection,
) -> RustLaneRequirements {
    let workspace_graph = workspace_metadata(repository_root)
        .ok()
        .and_then(|metadata| WorkspaceGraph::from_metadata(&metadata, repository_root).ok());
    rust_lane_requirements(
        macos_verification_required,
        rust_test_selection,
        workspace_graph.as_ref(),
    )
}

pub(crate) fn rust_lane_requirements(
    macos_verification_required: bool,
    rust_test_selection: &RustTestSelection,
    workspace_graph: Option<&WorkspaceGraph>,
) -> RustLaneRequirements {
    let (rust_core, integration_contracts, rest_contracts, e2e_journeys, unit_slice_2) =
        match rust_test_selection {
            RustTestSelection::All { .. } => (true, true, true, true, true),
            RustTestSelection::Packages(package_names) => (
                !package_names.is_empty(),
                selection_has_integration_targets(package_names, workspace_graph),
                package_names.contains(REST_CONTRACTS_PACKAGE),
                package_names.contains(E2E_JOURNEYS_PACKAGE),
                package_names.len() >= 2,
            ),
        };
    RustLaneRequirements {
        rust_core: macos_verification_required && rust_core,
        integration_contracts: macos_verification_required && integration_contracts,
        rest_contracts: macos_verification_required && rest_contracts,
        e2e_journeys: macos_verification_required && e2e_journeys,
        unit_slice_2: macos_verification_required && unit_slice_2,
    }
}

fn selection_has_integration_targets(
    package_names: &BTreeSet<String>,
    workspace_graph: Option<&WorkspaceGraph>,
) -> bool {
    let Some(workspace_graph) = workspace_graph else {
        return !package_names.is_empty();
    };
    package_names.iter().any(|package_name| {
        workspace_graph
            .packages
            .get(package_name)
            .is_some_and(|package| {
                INTEGRATION_ARCHIVE_TARGETS
                    .iter()
                    .any(|target_name| package.test_target_names.contains(*target_name))
            })
    })
}

/// The alias whose package list is the set of packages the macOS lanes test.
pub(crate) const LANE_PACKAGES_ALIAS: &str = "test-integration";
const STATUS_PREFIX: &str = "[rust-test-selection]";

/// The classifier's answer for one pull request, or `all` when the
/// repository cannot be read, since a missing answer must never skip tests.
pub(crate) fn rust_test_selection_for(
    repository_root: &Path,
    changed_paths: &[String],
    native_inputs_changed: bool,
    base_lockfile_text: Option<&str>,
    head_lockfile_text: Option<&str>,
) -> RustTestSelection {
    match read_selection_inputs(repository_root) {
        Ok((workspace_graph, external_readers, lane_package_names)) => select_rust_tests(
            changed_paths,
            &workspace_graph,
            &external_readers,
            &lane_package_names,
            native_inputs_changed,
            base_lockfile_text,
            head_lockfile_text,
        ),
        Err(read_error) => RustTestSelection::All {
            reason: format!("selection inputs unreadable: {read_error}"),
        },
    }
}

/// The one file under `.cargo/` whose edits are read before they select every test.
pub(crate) const CARGO_CONFIG_PATH: &str = ".cargo/config.toml";
/// Where an alias can be run by name: the workflows, the actions, `tools/`,
/// and `xtask/src/`, which resolve the lane aliases.
const ALIAS_RUNNER_PATH_PREFIXES: &[&str] = &[
    ".github/workflows/",
    ".github/actions/",
    "tools/",
    "xtask/src/",
];

/// `changed_paths` as test selection should see them: without
/// `.cargo/config.toml` when its edit cannot change what a lane compiles or
/// runs (see `cargo_config_edit`). The texts are the file before and after the
/// change; a text or a runner that cannot be read keeps the path, so the edit
/// selects every test as it always did.
pub(crate) fn paths_that_can_change_tests(
    repository_root: &Path,
    changed_paths: &[String],
    base_config_text: Option<String>,
    head_config_text: Option<String>,
) -> Vec<String> {
    let is_config_changed = changed_paths
        .iter()
        .any(|changed_path| changed_path == CARGO_CONFIG_PATH);
    let (true, Some(base_config_text), Some(head_config_text)) =
        (is_config_changed, base_config_text, head_config_text)
    else {
        return changed_paths.to_vec();
    };
    let Ok(alias_runner_texts) = alias_runner_texts(repository_root) else {
        return changed_paths.to_vec();
    };
    if cargo_config_edit::cargo_config_edit_reaches_a_lane(
        &base_config_text,
        &head_config_text,
        &alias_runner_texts,
    ) {
        return changed_paths.to_vec();
    }
    eprintln!("{STATUS_PREFIX} cargo_config_edit=no-lane-runs-it selects=nothing");
    let mut selection_paths = changed_paths.to_vec();
    selection_paths.retain(|changed_path| changed_path != CARGO_CONFIG_PATH);
    selection_paths
}

/// Every tracked file that can run an alias by name. One unreadable file
/// fails the read: an alias it runs would otherwise go unseen.
fn alias_runner_texts(repository_root: &Path) -> Result<Vec<String>, String> {
    let mut runner_texts = Vec::new();
    for tracked_path in tracked_repository_files(repository_root)? {
        let is_alias_runner = ALIAS_RUNNER_PATH_PREFIXES
            .iter()
            .any(|runner_prefix| tracked_path.starts_with(runner_prefix));
        if !is_alias_runner {
            continue;
        }
        runner_texts.push(
            std::fs::read_to_string(repository_root.join(&tracked_path))
                .map_err(|error| format!("cannot read {tracked_path}: {error}"))?,
        );
    }
    Ok(runner_texts)
}

pub(crate) type WorkspacePackageInputs = (WorkspaceGraph, BTreeMap<String, BTreeSet<String>>);

type SelectionInputs = (
    WorkspaceGraph,
    BTreeMap<String, BTreeSet<String>>,
    BTreeSet<String>,
);

pub fn workspace_package_inputs(repository_root: &Path) -> Result<WorkspacePackageInputs, String> {
    let workspace_graph =
        WorkspaceGraph::from_metadata(&workspace_metadata(repository_root)?, repository_root)?;
    let known_repository_files = tracked_repository_files(repository_root)?;
    let readers = external_readers(repository_root, &workspace_graph, &known_repository_files);
    Ok((workspace_graph, readers))
}

fn read_selection_inputs(repository_root: &Path) -> Result<SelectionInputs, String> {
    let (workspace_graph, readers) = workspace_package_inputs(repository_root)?;
    let lane_package_names = lane_package_names(repository_root)?;
    Ok((workspace_graph, readers, lane_package_names))
}

/// The answer as the classifier publishes it.
pub(crate) fn selection_output_value(rust_test_selection: &RustTestSelection) -> String {
    match rust_test_selection {
        RustTestSelection::All { .. } => "all".to_owned(),
        RustTestSelection::Packages(package_names) if package_names.is_empty() => "none".to_owned(),
        RustTestSelection::Packages(package_names) => {
            package_names.iter().cloned().collect::<Vec<_>>().join(" ")
        }
    }
}

/// Reads an answer back: `all`, `none` or a package list.
pub(crate) fn selection_from_output_value(output_value: &str) -> RustTestSelection {
    match output_value.trim() {
        "all" | "" => RustTestSelection::All {
            reason: "classifier selected all".to_owned(),
        },
        "none" => RustTestSelection::Packages(BTreeSet::new()),
        package_list => RustTestSelection::Packages(
            package_list.split_whitespace().map(str::to_owned).collect(),
        ),
    }
}

struct SelectedCargoArguments<'a> {
    selection_value: &'a str,
    package_slice: Option<PackageSlice>,
    alias_name: &'a str,
    extra_arguments: &'a [String],
}

/// `cargo xtask selected-cargo --selection VALUE [--package-slice K/N] ALIAS [ARGUMENT ...]`:
/// runs the alias narrowed to the selection (and optional balanced slice), or says why it runs nothing.
pub fn run_selected_cargo(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    let parsed_arguments = parse_selected_cargo_arguments(arguments)?;
    let cargo_arguments = resolve_selected_cargo_arguments(repository_root, &parsed_arguments)?;
    let alias_name = parsed_arguments.alias_name;
    let selection_value = parsed_arguments.selection_value;
    let Some(cargo_arguments) = cargo_arguments else {
        eprintln!(
            "{STATUS_PREFIX} alias={alias_name} status=skipped reason=no-selected-package-has-these-targets"
        );
        return Ok(());
    };
    eprintln!("{STATUS_PREFIX} alias={alias_name} status=start selection={selection_value}");
    run_cargo(repository_root, &cargo_arguments)
}

fn resolve_selected_cargo_arguments(
    repository_root: &Path,
    parsed_arguments: &SelectedCargoArguments<'_>,
) -> Result<Option<Vec<String>>, String> {
    let rust_test_selection = selection_from_output_value(parsed_arguments.selection_value);
    let alias_text = read_alias_text(repository_root, parsed_arguments.alias_name)?;
    if matches!(rust_test_selection, RustTestSelection::All { .. })
        && parsed_arguments.package_slice.is_none()
    {
        return Ok(Some(whole_alias_arguments(
            &alias_text,
            parsed_arguments.extra_arguments,
        )));
    }
    let workspace_graph =
        WorkspaceGraph::from_metadata(&workspace_metadata(repository_root)?, repository_root)?;
    let effective_packages = effective_selected_packages(
        repository_root,
        &rust_test_selection,
        parsed_arguments.package_slice,
        &workspace_graph,
    )?;
    Ok(narrowed_alias_arguments(
        &alias_text,
        parsed_arguments.extra_arguments,
        &effective_packages,
        &workspace_graph,
    ))
}

fn effective_selected_packages(
    repository_root: &Path,
    selection: &RustTestSelection,
    package_slice: Option<PackageSlice>,
    workspace_graph: &WorkspaceGraph,
) -> Result<BTreeSet<String>, String> {
    let base_packages = match selection {
        RustTestSelection::All { .. } => lane_package_names(repository_root)?,
        RustTestSelection::Packages(package_names) => package_names.clone(),
    };
    Ok(match package_slice {
        Some(slice) => {
            slice_packages_by_weight(&base_packages, workspace_graph, repository_root, slice)
        }
        None => base_packages,
    })
}

fn selected_cargo_usage_error() -> String {
    format!(
        "{STATUS_PREFIX} usage: cargo xtask selected-cargo --selection all|none|PACKAGES [--package-slice K/N] ALIAS [ARGUMENT ...]"
    )
}

fn parse_selected_cargo_arguments(
    arguments: &[String],
) -> Result<SelectedCargoArguments<'_>, String> {
    let [selection_flag, selection_value, rest @ ..] = arguments else {
        return Err(selected_cargo_usage_error());
    };
    if selection_flag != "--selection" {
        return Err(format!(
            "{STATUS_PREFIX} expected --selection, got {selection_flag}"
        ));
    }
    if rest.first().map(String::as_str) == Some("--package-slice") {
        let [_, slice_text, alias_name, extra_arguments @ ..] = rest else {
            return Err(selected_cargo_usage_error());
        };
        let package_slice = PackageSlice::parse(slice_text)
            .map_err(|problem| format!("{STATUS_PREFIX} {problem}"))?;
        Ok(SelectedCargoArguments {
            selection_value,
            package_slice: Some(package_slice),
            alias_name,
            extra_arguments,
        })
    } else {
        let [alias_name, extra_arguments @ ..] = rest else {
            return Err(selected_cargo_usage_error());
        };
        Ok(SelectedCargoArguments {
            selection_value,
            package_slice: None,
            alias_name,
            extra_arguments,
        })
    }
}

fn run_cargo(repository_root: &Path, cargo_arguments: &[String]) -> Result<(), String> {
    let cargo_status = Command::new("cargo")
        .current_dir(repository_root)
        .args(cargo_arguments)
        .status()
        .map_err(|error| format!("{STATUS_PREFIX} cargo did not start: {error}"))?;
    if cargo_status.success() {
        Ok(())
    } else {
        Err(format!(
            "{STATUS_PREFIX} cargo {} failed: {cargo_status}",
            cargo_arguments.join(" ")
        ))
    }
}

/// The workspace's packages from the runner's stable cargo. The package
/// graph does not depend on the compiler, and the classifier's job has no
/// pinned toolchain installed; asking stable keeps a toolchain download off
/// the job every lane waits on.
fn workspace_metadata(repository_root: &Path) -> Result<String, String> {
    let metadata_output = Command::new("cargo")
        .env("RUSTUP_TOOLCHAIN", "stable")
        .args([
            "metadata",
            "--no-deps",
            "--format-version",
            "1",
            "--offline",
            "--manifest-path",
        ])
        .arg(repository_root.join("Cargo.toml"))
        .output()
        .map_err(|error| format!("cargo metadata did not start: {error}"))?;
    if !metadata_output.status.success() {
        return Err(format!(
            "cargo metadata failed: {}",
            String::from_utf8_lossy(&metadata_output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&metadata_output.stdout).into_owned())
}

fn tracked_repository_files(repository_root: &Path) -> Result<BTreeSet<String>, String> {
    let git_output = Command::new("git")
        .arg("-C")
        .arg(repository_root)
        .args(["ls-files", "-z"])
        .output()
        .map_err(|error| format!("git ls-files did not start: {error}"))?;
    if !git_output.status.success() {
        return Err("git ls-files failed".to_owned());
    }
    Ok(String::from_utf8_lossy(&git_output.stdout)
        .split('\0')
        .filter(|tracked_path| !tracked_path.is_empty())
        .map(str::to_owned)
        .collect())
}

/// Maps each path a package reads from outside its folder to its readers,
/// scanning every tracked Rust source of every package.
fn external_readers(
    repository_root: &Path,
    workspace_graph: &WorkspaceGraph,
    known_repository_files: &BTreeSet<String>,
) -> BTreeMap<String, BTreeSet<String>> {
    let mut readers_by_path: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for tracked_path in known_repository_files {
        if !tracked_path.ends_with(".rs") {
            continue;
        }
        let Some(package_name) = workspace_graph.owning_package(tracked_path) else {
            continue;
        };
        let Ok(source_text) = std::fs::read_to_string(repository_root.join(tracked_path)) else {
            continue;
        };
        let package_directory = &workspace_graph.packages[package_name].relative_directory;
        for read_path in external_reads::external_paths_read_by(
            package_directory,
            tracked_path,
            &source_text,
            known_repository_files,
        ) {
            readers_by_path
                .entry(read_path)
                .or_default()
                .insert(package_name.to_owned());
        }
    }
    readers_by_path
}

fn lane_package_names(repository_root: &Path) -> Result<BTreeSet<String>, String> {
    let alias_text = read_alias_text(repository_root, LANE_PACKAGES_ALIAS)?;
    let mut package_names = BTreeSet::new();
    let alias_tokens = alias_arguments(&alias_text);
    for token_pair in alias_tokens.windows(2) {
        if token_pair[0] == "-p" {
            package_names.insert(token_pair[1].clone());
        }
    }
    if package_names.is_empty() {
        return Err(format!("alias {LANE_PACKAGES_ALIAS} lists no packages"));
    }
    Ok(package_names)
}

/// The text of `alias_name` in `.cargo/config.toml`'s `[alias]` table, or,
/// for a lane alias, the command its lane builds.
fn read_alias_text(repository_root: &Path, alias_name: &str) -> Result<String, String> {
    let config_text = std::fs::read_to_string(repository_root.join(".cargo/config.toml"))
        .map_err(|error| format!("cannot read .cargo/config.toml: {error}"))?;
    crate::test_lanes::resolved_alias_text(
        repository_root,
        alias_name,
        narrowed_alias::alias_text_from_config(&config_text, alias_name),
    )
}
