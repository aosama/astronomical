//! The test-lane ownership rule of `cargo xtask check-architecture` (issue #3198).
//!
//! Every workspace package must declare `[package.metadata.astronomical] test-lanes`
//! so `cargo xtask lane-cargo` can assemble each CI lane. A package that sets
//! `test-lanes = []` while containing Rust tests would silently skip pull-request
//! CI unless a dedicated job executes it. This module inspects the already-fetched
//! `cargo metadata` document, verifies the dedicated-CI allowlist has no stale or
//! redundant entries, and fails closed on any filesystem or parse error.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use proc_macro2::{Delimiter, TokenStream, TokenTree};
use serde_json::Value;

use crate::check_architecture::ArchitectureViolation;
use crate::test_lanes::{LaneDeclaration, lane_declarations_from_metadata};

pub(crate) const TEST_LANE_OWNERSHIP_RULE: &str = "every-tested-package-in-a-lane";
const TEST_LANE_OWNERSHIP_RATIONALE: &str = "a package containing tests must declare at least one entry in [package.metadata.astronomical] test-lanes unless a dedicated CI job runs it directly";
pub(crate) const TEST_LANE_OWNERSHIP_RULE_NAMES: [&str; 1] = [TEST_LANE_OWNERSHIP_RULE];

/// Workspace packages that intentionally declare `test-lanes = []` because
/// `.github/workflows/ci.yml` executes them through dedicated jobs:
/// - `neural-engine`: `neural-engine` job (`cargo test-neural-engine --locked`)
/// - `test-harness`: `neural-engine` job (`cargo test-test-harness-fixtures --locked`)
/// - `xtask` and `tools/xtask-*`: `config-contracts` (Linux) and `neural-engine` (macOS)
pub(crate) const DEDICATED_CI_LANE_PACKAGES: [&str; 8] = [
    "neural-engine",
    "test-harness",
    "xtask",
    "xtask-support",
    "xtask-ci",
    "xtask-checks",
    "xtask-app",
    "xtask-bench",
];

/// Checks every workspace member in `metadata_json_text` (a full
/// `cargo metadata --format-version 1` document) for unowned `test-lanes = []`
/// packages containing tests.
pub(crate) fn test_lane_ownership_violations(
    metadata_json_text: &str,
) -> Result<Vec<ArchitectureViolation>, String> {
    let workspace_only_json = workspace_members_metadata_json(metadata_json_text)?;
    let lane_declarations = lane_declarations_from_metadata(&workspace_only_json)?;
    validate_dedicated_ci_packages(&lane_declarations, &DEDICATED_CI_LANE_PACKAGES)?;
    let package_roots = workspace_package_test_roots(&workspace_only_json)?;
    let orphaned_packages = unowned_empty_lane_packages(
        &lane_declarations,
        &DEDICATED_CI_LANE_PACKAGES,
        |package_name| {
            let roots = package_roots
                .get(package_name)
                .ok_or_else(|| format!("missing manifest directory for package {package_name}"))?;
            roots_contain_rust_tests(roots)
        },
    )?;
    Ok(orphaned_packages
        .into_iter()
        .map(|package_name| ArchitectureViolation {
            rule_name: TEST_LANE_OWNERSHIP_RULE,
            rationale: TEST_LANE_OWNERSHIP_RATIONALE,
            dependency_chain: vec![package_name],
        })
        .collect())
}

fn workspace_members_metadata_json(metadata_json_text: &str) -> Result<String, String> {
    let document: Value = serde_json::from_str(metadata_json_text)
        .map_err(|error| format!("cargo metadata is not valid JSON: {error}"))?;
    let member_ids: BTreeSet<&str> = document
        .get("workspace_members")
        .and_then(Value::as_array)
        .ok_or("cargo metadata is missing the workspace_members array")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    if member_ids.is_empty() {
        return Err("cargo metadata workspace_members array is empty".to_owned());
    }
    let workspace_packages: Vec<&Value> = document
        .get("packages")
        .and_then(Value::as_array)
        .ok_or("cargo metadata is missing the packages array")?
        .iter()
        .filter(|package| {
            package
                .get("id")
                .and_then(Value::as_str)
                .is_some_and(|package_id| member_ids.contains(package_id))
        })
        .collect();
    serde_json::to_string(&serde_json::json!({ "packages": workspace_packages }))
        .map_err(|error| format!("failed to serialize workspace member metadata: {error}"))
}

pub(crate) fn validate_dedicated_ci_packages(
    lane_declarations: &BTreeMap<String, LaneDeclaration>,
    dedicated_ci_packages: &[&str],
) -> Result<(), String> {
    for dedicated_package in dedicated_ci_packages {
        let Some(declaration) = lane_declarations.get(*dedicated_package) else {
            return Err(format!(
                "[check-architecture] DEDICATED_CI_LANE_PACKAGES names unknown package {dedicated_package}; remove or rename it"
            ));
        };
        if !declaration.test_lanes.is_empty() {
            return Err(format!(
                "[check-architecture] DEDICATED_CI_LANE_PACKAGES names {dedicated_package}, which already declares test-lanes {:?}; remove it from the allowlist",
                declaration.test_lanes
            ));
        }
    }
    Ok(())
}

/// Pure core of the empty-lane check: returns sorted package names whose
/// `test-lanes` list is empty, that are not in `dedicated_ci_packages`, and for
/// which `package_has_tests` returns `Ok(true)`.
pub(crate) fn unowned_empty_lane_packages(
    lane_declarations: &BTreeMap<String, LaneDeclaration>,
    dedicated_ci_packages: &[&str],
    mut package_has_tests: impl FnMut(&str) -> Result<bool, String>,
) -> Result<Vec<String>, String> {
    let mut orphaned_packages = Vec::new();
    for (package_name, declaration) in lane_declarations {
        if declaration.test_lanes.is_empty()
            && !dedicated_ci_packages.contains(&package_name.as_str())
            && package_has_tests(package_name)?
        {
            orphaned_packages.push(package_name.clone());
        }
    }
    Ok(orphaned_packages)
}

fn workspace_package_test_roots(
    workspace_only_json: &str,
) -> Result<BTreeMap<String, Vec<PathBuf>>, String> {
    let document: Value = serde_json::from_str(workspace_only_json)
        .map_err(|error| format!("workspace metadata is not valid JSON: {error}"))?;
    let packages = document["packages"]
        .as_array()
        .ok_or("workspace metadata is missing packages")?;
    let mut roots_by_package = BTreeMap::new();
    for package in packages {
        let package_name = package["name"]
            .as_str()
            .ok_or("workspace package is missing name")?;
        let manifest_path = package["manifest_path"]
            .as_str()
            .ok_or_else(|| format!("workspace package {package_name} is missing manifest_path"))?;
        let package_directory = Path::new(manifest_path).parent().ok_or_else(|| {
            format!("manifest_path for {package_name} has no parent: {manifest_path}")
        })?;
        let mut roots = vec![
            package_directory.join("src"),
            package_directory.join("tests"),
        ];
        if let Some(targets) = package.get("targets").and_then(Value::as_array) {
            for target in targets {
                let is_test_target = target
                    .get("kind")
                    .and_then(Value::as_array)
                    .is_some_and(|kinds| kinds.iter().any(|kind| kind.as_str() == Some("test")));
                if is_test_target
                    && let Some(src_path) = target.get("src_path").and_then(Value::as_str)
                {
                    roots.push(PathBuf::from(src_path));
                }
            }
        }
        roots_by_package.insert(package_name.to_owned(), roots);
    }
    Ok(roots_by_package)
}

pub(crate) fn roots_contain_rust_tests(roots: &[PathBuf]) -> Result<bool, String> {
    for root in roots {
        if !root.exists() {
            continue;
        }
        if root.is_file() {
            if file_contains_test_attribute(root)? {
                return Ok(true);
            }
        } else if tree_contains_test_attribute(root)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn tree_contains_test_attribute(directory: &Path) -> Result<bool, String> {
    let entries = std::fs::read_dir(directory)
        .map_err(|error| format!("failed to read directory {}: {error}", directory.display()))?;
    for entry_result in entries {
        let entry = entry_result
            .map_err(|error| format!("failed to read entry in {}: {error}", directory.display()))?;
        let entry_path = entry.path();
        if entry_path.is_dir() && tree_contains_test_attribute(&entry_path)? {
            return Ok(true);
        }
        if entry_path
            .extension()
            .is_some_and(|extension| extension == "rs")
            && file_contains_test_attribute(&entry_path)?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn file_contains_test_attribute(file_path: &Path) -> Result<bool, String> {
    let source_text = std::fs::read_to_string(file_path)
        .map_err(|error| format!("failed to read {}: {error}", file_path.display()))?;
    Ok(source_contains_test_attribute(&source_text))
}

/// Tokenizes `source_text` with `proc_macro2` so comments and string literals
/// are ignored, then detects `#[test]`, `#[tokio::test...]`, and `#[cfg_attr(..., test)]`.
pub(crate) fn source_contains_test_attribute(source_text: &str) -> bool {
    let Ok(token_stream) = TokenStream::from_str(source_text) else {
        return false;
    };
    stream_contains_test_attribute(token_stream)
}

fn stream_contains_test_attribute(token_stream: TokenStream) -> bool {
    let tokens: Vec<TokenTree> = token_stream.into_iter().collect();
    for (token_index, token) in tokens.iter().enumerate() {
        match token {
            TokenTree::Punct(punct) if punct.as_char() == '#' => {
                if let Some(TokenTree::Group(group)) = tokens.get(token_index + 1)
                    && group.delimiter() == Delimiter::Bracket
                    && is_test_attribute_group(group.stream())
                {
                    return true;
                }
            }
            TokenTree::Group(group)
                if group.delimiter() == Delimiter::Brace
                    && stream_contains_test_attribute(group.stream()) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn is_test_attribute_group(inner_stream: TokenStream) -> bool {
    let tokens: Vec<TokenTree> = inner_stream.into_iter().collect();
    let ident_path: Vec<String> = tokens
        .iter()
        .take_while(|token| !matches!(token, TokenTree::Group(_)))
        .filter_map(|token| match token {
            TokenTree::Ident(ident) => Some(ident.to_string()),
            _ => None,
        })
        .collect();
    if matches!(ident_path.last().map(String::as_str), Some("test")) {
        return true;
    }
    if ident_path.as_slice() == ["cfg_attr"]
        && let Some(TokenTree::Group(group)) = tokens.last()
        && group.delimiter() == Delimiter::Parenthesis
    {
        return group
            .stream()
            .into_iter()
            .any(|token| matches!(token, TokenTree::Ident(ident) if ident == "test"));
    }
    false
}
