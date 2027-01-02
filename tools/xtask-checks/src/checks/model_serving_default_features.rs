//! `cargo xtask model-serving-default-features [--staged]` — lints every crate
//! under `crates/` whose default feature set leaves `direct-mlx` off, plus
//! each `crates/` crate that enables `direct-mlx` or `mlx` on its own
//! dependencies in an isolated call (issues #1719, #2340, #2994).
//!
//! Cargo's workspace pass unifies features across all workspace members, which
//! turns `direct-mlx` on for every engine and family crate and hides unused
//! imports or dead code that appear when building a crate standalone on its
//! default features. Discovering these crates dynamically from `cargo metadata`
//! keeps newly added model families and engine crates covered without editing a
//! static package list or a pre-commit path regex.
//!
//! Passing `--staged` narrows the check to the staged crates (or runs the full
//! discovered set when a `Cargo.toml`, `Cargo.lock`, `clippy.toml`, toolchain
//! file, or `.cargo/` config is staged).

use std::path::Path;
use std::process::Command;

use serde_json::Value;

use crate::host_platforms::{
    buildable_crates_under_crates_folder, packages_unbuildable_on_host, read_workspace_metadata,
};
use crate::staged_package_scope::{
    ClippyScope, explicit_staged_scope, staged_paths, workspace_members,
};
use crate::step_log::log_line;

const DIRECT_MLX_FEATURE: &str = "direct-mlx";
const MLX_FEATURE: &str = "mlx";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InvocationMode {
    AllDiscoveredCrates,
    StagedOnly,
}

/// Discovered `crates/` packages partitioned so default-world crates never
/// share a Cargo invocation with crates that turn MLX on unconditionally.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct DefaultFeaturesLintPlan {
    pub(crate) default_world_packages: Vec<String>,
    pub(crate) isolated_mlx_packages: Vec<String>,
}

impl DefaultFeaturesLintPlan {
    pub(crate) fn is_empty(&self) -> bool {
        self.default_world_packages.is_empty() && self.isolated_mlx_packages.is_empty()
    }
}

pub fn run(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    let invocation_mode = parse_invocation_mode(arguments)?;
    let active_plan = resolve_active_plan(repository_root, invocation_mode)?;
    execute_lint_plan(repository_root, &active_plan)
}

fn resolve_active_plan(
    repository_root: &Path,
    invocation_mode: InvocationMode,
) -> Result<DefaultFeaturesLintPlan, String> {
    let workspace_metadata = read_workspace_metadata(repository_root)?;
    let packages_left_out =
        packages_unbuildable_on_host(&workspace_metadata, std::env::consts::OS)?;
    let discovered_plan = discover_default_features_plan(&workspace_metadata, &packages_left_out)?;
    let requested_scope = resolve_requested_scope(repository_root, invocation_mode)?;
    Ok(filter_plan_for_scope(&discovered_plan, &requested_scope))
}

fn execute_lint_plan(
    repository_root: &Path,
    active_plan: &DefaultFeaturesLintPlan,
) -> Result<(), String> {
    if active_plan.is_empty() {
        log_line(&format!(
            "model-serving-default-features host={} skipped=no-matching-package",
            std::env::consts::OS
        ));
        return Ok(());
    }
    if !active_plan.default_world_packages.is_empty() {
        run_package_lint(repository_root, &active_plan.default_world_packages)?;
    }
    for isolated_package in &active_plan.isolated_mlx_packages {
        run_package_lint(repository_root, std::slice::from_ref(isolated_package))?;
    }
    Ok(())
}

pub(crate) fn parse_invocation_mode(arguments: &[String]) -> Result<InvocationMode, String> {
    match arguments {
        [] => Ok(InvocationMode::AllDiscoveredCrates),
        [single_argument] if single_argument == "--staged" => Ok(InvocationMode::StagedOnly),
        _ => Err("model-serving-default-features accepts at most --staged".to_owned()),
    }
}

fn resolve_requested_scope(
    repository_root: &Path,
    invocation_mode: InvocationMode,
) -> Result<ClippyScope, String> {
    match invocation_mode {
        InvocationMode::AllDiscoveredCrates => Ok(ClippyScope::Workspace),
        InvocationMode::StagedOnly => {
            let staged_file_paths = staged_paths(repository_root)?;
            let members = workspace_members(repository_root)?;
            Ok(explicit_staged_scope(&staged_file_paths, &members))
        }
    }
}

/// Discovers every host-buildable package under `<workspace_root>/crates/`
/// that either declares `direct-mlx` (default world) or unconditionally turns
/// `direct-mlx` / `mlx` on in `default` features or required dependencies
/// (isolated world).
pub(crate) fn discover_default_features_plan(
    workspace_metadata: &Value,
    packages_left_out: &[String],
) -> Result<DefaultFeaturesLintPlan, String> {
    let mut plan = DefaultFeaturesLintPlan::default();
    for (package_name, workspace_package) in
        buildable_crates_under_crates_folder(workspace_metadata, packages_left_out)?
    {
        if enables_mlx_by_default(workspace_package) {
            plan.isolated_mlx_packages.push(package_name.to_owned());
        } else if workspace_package["features"][DIRECT_MLX_FEATURE].is_array() {
            plan.default_world_packages.push(package_name.to_owned());
        }
    }
    Ok(plan)
}

pub(crate) fn filter_plan_for_scope(
    plan: &DefaultFeaturesLintPlan,
    scope: &ClippyScope,
) -> DefaultFeaturesLintPlan {
    match scope {
        ClippyScope::Workspace => plan.clone(),
        ClippyScope::Packages(selected_packages) => DefaultFeaturesLintPlan {
            default_world_packages: retain_selected_packages(
                &plan.default_world_packages,
                selected_packages,
            ),
            isolated_mlx_packages: retain_selected_packages(
                &plan.isolated_mlx_packages,
                selected_packages,
            ),
        },
    }
}

fn retain_selected_packages(
    discovered_packages: &[String],
    selected_packages: &[String],
) -> Vec<String> {
    discovered_packages
        .iter()
        .filter(|package_name| selected_packages.contains(package_name))
        .cloned()
        .collect()
}

fn enables_mlx_by_default(workspace_package: &Value) -> bool {
    default_feature_enables_mlx(workspace_package)
        || required_dependency_enables_mlx(workspace_package)
}

fn default_feature_enables_mlx(workspace_package: &Value) -> bool {
    let Some(default_entries) = workspace_package["features"]["default"].as_array() else {
        return false;
    };
    default_entries
        .iter()
        .filter_map(Value::as_str)
        .any(is_mlx_feature_token)
}

fn required_dependency_enables_mlx(workspace_package: &Value) -> bool {
    let Some(dependencies) = workspace_package["dependencies"].as_array() else {
        return false;
    };
    for dependency in dependencies {
        let is_optional = dependency["optional"].as_bool().unwrap_or(false);
        let is_dev_dependency = dependency["kind"].as_str() == Some("dev");
        if is_optional || is_dev_dependency {
            continue;
        }
        let Some(enabled_features) = dependency["features"].as_array() else {
            continue;
        };
        if enabled_features
            .iter()
            .filter_map(Value::as_str)
            .any(is_mlx_feature_token)
        {
            return true;
        }
    }
    false
}

fn is_mlx_feature_token(feature_token: &str) -> bool {
    let normalized_feature = feature_token
        .rsplit_once('/')
        .map_or(feature_token, |(_dependency_prefix, feature_name)| {
            feature_name
        });
    normalized_feature == DIRECT_MLX_FEATURE || normalized_feature == MLX_FEATURE
}

fn run_package_lint(repository_root: &Path, package_names: &[String]) -> Result<(), String> {
    let lint_status = match package_clippy_command(repository_root, package_names).status() {
        Ok(lint_status) => lint_status,
        Err(spawn_error) => return Err(format!("cargo could not start: {spawn_error}")),
    };
    if !lint_status.success() {
        return Err(format!(
            "clippy failed on {} ({lint_status})",
            package_names.join(", ")
        ));
    }
    Ok(())
}

pub(crate) fn package_clippy_command(repository_root: &Path, package_names: &[String]) -> Command {
    let mut clippy_command = Command::new("cargo");
    clippy_command.arg("clippy").current_dir(repository_root);
    for package_name in package_names {
        clippy_command.args(["-p", package_name]);
    }
    clippy_command.arg("--all-targets");
    clippy_command
}
