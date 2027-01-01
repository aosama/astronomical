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
/// sorting packages descending by their `src/` Rust byte count (ties broken by
/// package name) and dealing them in snake order (`1, 2, ..., N, N, ..., 2, 1`).
pub(crate) fn slice_packages_by_weight(
    package_names: &BTreeSet<String>,
    workspace_graph: &WorkspaceGraph,
    repository_root: &Path,
    slice: PackageSlice,
) -> BTreeSet<String> {
    let weights: Vec<(String, u64)> = package_names
        .iter()
        .map(|package_name| {
            let weight_bytes = workspace_graph
                .packages
                .get(package_name)
                .map(|package| {
                    rust_source_bytes(
                        &repository_root
                            .join(&package.relative_directory)
                            .join("src"),
                    )
                })
                .unwrap_or(0);
            (package_name.clone(), weight_bytes)
        })
        .collect();
    slice_weighted_packages(&weights, slice)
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
