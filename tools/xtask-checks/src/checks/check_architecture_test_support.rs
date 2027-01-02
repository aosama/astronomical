//! What the folder-derived architecture rules' tests share: a `cargo
//! metadata` document built from packages placed in folders.

use std::path::Path;

use crate::rust_test_selection::WorkspaceGraph;

/// Shared fictional workspace graph for `acceptance_feature_lint` and
/// `verify_pushed` unit tests.
pub(crate) fn fictional_graph() -> WorkspaceGraph {
    let metadata = serde_json::json!({
        "packages": [
            {"name": "core", "manifest_path": "/repo/crates/core/Cargo.toml", "targets": [{"name": "core", "kind": ["lib"]}], "dependencies": [{"name": "serde_json", "kind": null}]},
            {"name": "engine", "manifest_path": "/repo/crates/engine/Cargo.toml", "targets": [{"name": "engine", "kind": ["lib"]}, {"name": "integration_tests", "kind": ["test"]}], "dependencies": [{"name": "core", "kind": null, "path": "/repo/crates/core"}]},
            {"name": "daemon", "manifest_path": "/repo/apps/daemon/Cargo.toml", "targets": [{"name": "daemon", "kind": ["lib"]}, {"name": "rest_api_tests", "kind": ["test"]}, {"name": "integration_tests", "kind": ["test"]}], "dependencies": [{"name": "engine", "kind": null, "path": "/repo/crates/engine"}]},
            {"name": "e2e", "manifest_path": "/repo/verification/e2e/Cargo.toml", "targets": [{"name": "e2e", "kind": ["test"]}], "dependencies": [{"name": "daemon", "kind": "dev", "path": "/repo/apps/daemon"}]},
            {"name": "tool", "manifest_path": "/repo/tools/tool/Cargo.toml", "targets": [{"name": "tool", "kind": ["bin"]}], "dependencies": []}
        ]
    })
    .to_string();
    WorkspaceGraph::from_metadata(&metadata, Path::new("/repo")).expect("fictional metadata parses")
}

/// Minimal `cargo metadata` document whose packages are the given
/// `(name, manifest folder below the workspace, dependency names)` tuples.
pub(crate) fn metadata_document_for(packages: &[(&str, &str, Vec<&str>)]) -> String {
    metadata_document_for_with_roles(packages, &[])
}

/// Like [`metadata_document_for`], attaching `[package.metadata.astronomical]
/// family-role = "<role>"` to every package listed in `family_roles`.
pub(crate) fn metadata_document_for_with_roles(
    packages: &[(&str, &str, Vec<&str>)],
    family_roles: &[(&str, &str)],
) -> String {
    let mut package_json_entries = Vec::new();
    for (package_name, manifest_folder, dependency_names) in packages {
        let mut dependency_json_entries = Vec::new();
        for dependency_name in dependency_names {
            dependency_json_entries.push(format!(
                "{{\"name\":\"{dependency_name}\",\"kind\":\"normal\"}}"
            ));
        }
        let metadata_field = match family_roles
            .iter()
            .find(|(role_package, _)| role_package == package_name)
        {
            Some((_, role)) => {
                format!(",\"metadata\":{{\"astronomical\":{{\"family-role\":\"{role}\"}}}}")
            }
            None => String::new(),
        };
        package_json_entries.push(format!(
            "{{\"name\":\"{package_name}\",\"manifest_path\":\"/workspace/{manifest_folder}/Cargo.toml\",\"dependencies\":[{}]{metadata_field}}}",
            dependency_json_entries.join(",")
        ));
    }
    format!("{{\"packages\":[{}]}}", package_json_entries.join(","))
}

/// Replaces `package_name`'s outgoing dependencies in a synthetic package list.
pub(crate) fn with_dependencies(
    mut packages: Vec<(&'static str, &'static str, Vec<&'static str>)>,
    package_name: &str,
    dependency_names: Vec<&'static str>,
) -> Vec<(&'static str, &'static str, Vec<&'static str>)> {
    if let Some(package) = packages
        .iter_mut()
        .find(|package| package.0 == package_name)
    {
        package.2 = dependency_names;
    }
    packages
}
