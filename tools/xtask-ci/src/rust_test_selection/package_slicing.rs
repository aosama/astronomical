//! Deterministic snake-order package partitioning by `src/` `.rs` byte size so
//! parallel CI unit-build runners each compile roughly equal source volume
//! without hardcoding crate names.

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::path::Path;

use super::workspace_graph::WorkspaceGraph;

/// One 1-based slice `slice_index` of `slice_count` total slices (`1 <= K <= N`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PackageSlice {
    pub slice_index: usize,
    pub slice_count: usize,
}

impl PackageSlice {
    pub(crate) fn parse(slice_text: &str) -> Result<Self, String> {
        let Some((index_text, count_text)) = slice_text.split_once('/') else {
            return Err(format!(
                "invalid --package-slice {slice_text:?}: expected K/N"
            ));
        };
        let slice_index: usize = index_text
            .parse()
            .map_err(|_| format!("invalid slice index in {slice_text:?}"))?;
        let slice_count: usize = count_text
            .parse()
            .map_err(|_| format!("invalid slice count in {slice_text:?}"))?;
        if slice_count == 0 || slice_index == 0 || slice_index > slice_count {
            return Err(format!(
                "invalid --package-slice {slice_text:?}: require 1 <= K <= N"
            ));
        }
        Ok(Self {
            slice_index,
            slice_count,
        })
    }
}

/// Partition `package_names` into `slice.slice_count` balanced subsets by
/// splitting `direct-mlx` and non-`direct-mlx` packages into separate
/// descending-weight snake passes (`1, 2, ..., N, N, ..., 2, 1`) and merging
/// their assignments. Separating the two groups prevents heavy GPU crates from
/// clustering onto one build slice and serializing behind a single runner.
pub(crate) fn slice_packages_by_weight(
    package_names: &BTreeSet<String>,
    workspace_graph: &WorkspaceGraph,
    repository_root: &Path,
    slice: PackageSlice,
) -> BTreeSet<String> {
    let mut direct_mlx_packages = Vec::new();
    let mut non_direct_mlx_packages = Vec::new();
    for package_name in package_names {
        let (weight_bytes, is_direct_mlx) = workspace_graph
            .packages
            .get(package_name)
            .map(|package| {
                let package_directory = repository_root.join(&package.relative_directory);
                let weight_bytes = rust_source_bytes(&package_directory.join("src"));
                let is_direct_mlx = std::fs::read_to_string(package_directory.join("Cargo.toml"))
                    .is_ok_and(|manifest_text| has_direct_mlx_lane_feature(&manifest_text));
                (weight_bytes, is_direct_mlx)
            })
            .unwrap_or((0, false));
        if is_direct_mlx {
            direct_mlx_packages.push((package_name.clone(), weight_bytes));
        } else {
            non_direct_mlx_packages.push((package_name.clone(), weight_bytes));
        }
    }
    slice_classified_packages(&direct_mlx_packages, &non_direct_mlx_packages, slice)
}

pub(crate) fn slice_classified_packages(
    direct_mlx_packages: &[(String, u64)],
    non_direct_mlx_packages: &[(String, u64)],
    slice: PackageSlice,
) -> BTreeSet<String> {
    let mut selected_for_slice = slice_weighted_packages(direct_mlx_packages, slice);
    selected_for_slice.extend(slice_weighted_packages(non_direct_mlx_packages, slice));
    selected_for_slice
}

/// Checks `[package.metadata.astronomical]` for a non-empty
/// `direct-mlx-lane-feature` value without adding a TOML parser dependency.
pub(crate) fn has_direct_mlx_lane_feature(manifest_text: &str) -> bool {
    let mut is_in_astronomical_metadata = false;
    for manifest_line in manifest_text.lines() {
        let code_segment = manifest_line.split('#').next().unwrap_or("").trim();
        if code_segment.is_empty() {
            continue;
        }
        if code_segment.starts_with('[') && code_segment.ends_with(']') {
            is_in_astronomical_metadata = code_segment == "[package.metadata.astronomical]";
            continue;
        }
        if !is_in_astronomical_metadata {
            continue;
        }
        let Some((key_text, value_text)) = code_segment.split_once('=') else {
            continue;
        };
        if key_text.trim() == "direct-mlx-lane-feature" {
            let feature_name = value_text.trim().trim_matches('"').trim_matches('\'');
            return !feature_name.is_empty();
        }
    }
    false
}

pub(crate) fn slice_weighted_packages(
    weighted_packages: &[(String, u64)],
    slice: PackageSlice,
) -> BTreeSet<String> {
    let mut ordered: Vec<&(String, u64)> = weighted_packages.iter().collect();
    ordered.sort_by_key(|(package_name, weight_bytes)| {
        (Reverse(*weight_bytes), package_name.as_str())
    });
    let mut selected_for_slice = BTreeSet::new();
    for (position, (package_name, _)) in ordered.into_iter().enumerate() {
        let row_index = position / slice.slice_count;
        let column_index = position % slice.slice_count;
        let assigned_slice = if row_index.is_multiple_of(2) {
            column_index + 1
        } else {
            slice.slice_count - column_index
        };
        if assigned_slice == slice.slice_index {
            selected_for_slice.insert(package_name.clone());
        }
    }
    selected_for_slice
}

fn rust_source_bytes(directory: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return 0;
    };
    let mut total_bytes = 0u64;
    for entry in entries.flatten() {
        let entry_path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            total_bytes = total_bytes.saturating_add(rust_source_bytes(&entry_path));
        } else if file_type.is_file()
            && entry_path.extension().and_then(|ext| ext.to_str()) == Some("rs")
            && let Ok(metadata) = entry.metadata()
        {
            total_bytes = total_bytes.saturating_add(metadata.len());
        }
    }
    total_bytes
}
