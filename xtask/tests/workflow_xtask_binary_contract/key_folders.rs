use std::collections::BTreeSet;
use std::path::Path;

use crate::contract_support::repository_root;

const XTASK_FOLDER: &str = "xtask";

fn manifest_text_of(package_folder: &str) -> String {
    std::fs::read_to_string(repository_root().join(package_folder).join("Cargo.toml"))
        .expect("the package manifest should be readable")
}

fn path_value_of(dependency_line: &str) -> Option<&str> {
    let after_path_key = dependency_line.split("path = \"").nth(1)?;
    after_path_key.split('"').next()
}

fn dependency_name_of(dependency_line: &str) -> &str {
    let name_end = dependency_line
        .find(['=', '.', ' '])
        .unwrap_or(dependency_line.len());
    &dependency_line[..name_end]
}

/// Sections whose crates link into the binary; dev-dependencies do not.
fn is_linked_dependency_section(section_header: &str) -> bool {
    section_header == "[dependencies]" || section_header == "[build-dependencies]"
}

/// Path dependencies a manifest links. A direct entry is relative to that manifest; an
/// entry inherited from the workspace table is relative to the repository root, marked
/// by a leading `/` so the walk can resolve each from the right folder.
pub(crate) fn linked_path_dependencies(
    manifest_text: &str,
    workspace_manifest_text: &str,
) -> Vec<String> {
    let mut relative_paths = Vec::new();
    let mut is_in_linked_section = false;
    for manifest_line in manifest_text.lines() {
        if manifest_line.starts_with('[') {
            is_in_linked_section = is_linked_dependency_section(manifest_line.trim());
            continue;
        }
        if !is_in_linked_section {
            continue;
        }
        if let Some(direct_path) = path_value_of(manifest_line) {
            relative_paths.push(direct_path.to_owned());
        } else if let Some(inherited_path) =
            workspace_dependency_path(workspace_manifest_text, manifest_line)
        {
            relative_paths.push(inherited_path);
        }
    }
    relative_paths
}

fn workspace_dependency_path(
    workspace_manifest_text: &str,
    dependency_line: &str,
) -> Option<String> {
    if !dependency_line.contains("workspace = true") {
        return None;
    }
    let dependency_name = dependency_name_of(dependency_line);
    let mut is_in_workspace_table = false;
    for workspace_line in workspace_manifest_text.lines() {
        if workspace_line.starts_with('[') {
            is_in_workspace_table = workspace_line.trim() == "[workspace.dependencies]";
            continue;
        }
        if is_in_workspace_table && dependency_name_of(workspace_line) == dependency_name {
            return path_value_of(workspace_line)
                .map(str::to_owned)
                .map(mark_as_repository_relative);
        }
    }
    None
}

fn mark_as_repository_relative(workspace_path: String) -> String {
    format!("/{workspace_path}")
}

fn repository_relative_folder(package_folder: &str, dependency_path: &str) -> String {
    let root = repository_root();
    let base_folder = match dependency_path.strip_prefix('/') {
        Some(_) => root.clone(),
        None => root.join(package_folder),
    };
    let resolved_folder = base_folder
        .join(dependency_path.trim_start_matches('/'))
        .canonicalize()
        .expect("a path dependency should resolve");
    let folder_inside_repository: &Path = resolved_folder
        .strip_prefix(&root)
        .expect("a path dependency should sit inside the repository");
    folder_inside_repository.to_string_lossy().into_owned()
}

/// The folder of every package the xtask binary links from this repository.
pub(crate) fn folders_linked_into_xtask() -> BTreeSet<String> {
    let workspace_manifest_text = std::fs::read_to_string(repository_root().join("Cargo.toml"))
        .expect("the workspace manifest should be readable");
    let mut linked_folders = BTreeSet::new();
    let mut folders_to_visit = vec![XTASK_FOLDER.to_owned()];
    while let Some(package_folder) = folders_to_visit.pop() {
        if !linked_folders.insert(package_folder.clone()) {
            continue;
        }
        let manifest_text = manifest_text_of(&package_folder);
        for relative_path in linked_path_dependencies(&manifest_text, &workspace_manifest_text) {
            folders_to_visit.push(repository_relative_folder(&package_folder, &relative_path));
        }
    }
    linked_folders
}

pub(crate) fn folders_missing_from_key(key_text: &str, folders: &BTreeSet<String>) -> Vec<String> {
    let mut missing_folders = Vec::new();
    for package_folder in folders {
        if !key_text.contains(&format!("'{package_folder}/**'")) {
            missing_folders.push(package_folder.clone());
        }
    }
    missing_folders
}

pub(crate) fn unexpected_folders_in_key(
    key_text: &str,
    linked_folders: &BTreeSet<String>,
) -> Vec<String> {
    let mut unexpected_folders = Vec::new();
    for quoted_segment in key_text.split('\'').skip(1).step_by(2) {
        if let Some(folder) = quoted_segment.strip_suffix("/**")
            && !linked_folders.contains(folder)
        {
            unexpected_folders.push(folder.to_owned());
        }
    }
    unexpected_folders
}
