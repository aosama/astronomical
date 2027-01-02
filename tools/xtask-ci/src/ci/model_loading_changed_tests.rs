use std::path::Path;

use crate::model_loading_changed::{
    ADDITIONAL_MODEL_LOADING_PATHS, model_loading_paths, parse_previous_tag, watched_paths_changed,
};

const REPOSITORY_ROOT: &str = "/fixture/repository";

/// One workspace package for a fixture document: its name, its folder under
/// the repository root, and its dependencies as (name, kind, is_local).
struct FixturePackage<'fixture> {
    name: &'fixture str,
    folder: String,
    dependencies: Vec<(&'fixture str, Option<&'fixture str>, bool)>,
}

/// A minimal `cargo metadata --no-deps` document for the given packages.
fn metadata_document_for(packages: &[FixturePackage]) -> String {
    let mut package_entries = Vec::new();
    for package in packages {
        let mut dependency_entries = Vec::new();
        for (dependency_name, dependency_kind, is_local) in &package.dependencies {
            let kind_json = match dependency_kind {
                Some(kind_text) => format!("\"{kind_text}\""),
                None => "null".to_owned(),
            };
            let path_json = if *is_local {
                format!(",\"path\":\"{REPOSITORY_ROOT}/crates/{dependency_name}\"")
            } else {
                String::new()
            };
            dependency_entries.push(format!(
                "{{\"name\":\"{dependency_name}\",\"kind\":{kind_json}{path_json}}}"
            ));
        }
        package_entries.push(format!(
            "{{\"name\":\"{}\",\"manifest_path\":\"{REPOSITORY_ROOT}/{}/Cargo.toml\",\"dependencies\":[{}]}}",
            package.name,
            package.folder,
            dependency_entries.join(",")
        ));
    }
    format!("{{\"packages\":[{}]}}", package_entries.join(","))
}

fn worker_package(
    dependencies: Vec<(&'static str, Option<&'static str>, bool)>,
) -> FixturePackage<'static> {
    FixturePackage {
        name: "astronomical-inference-worker",
        folder: "apps/inference-worker".to_owned(),
        dependencies,
    }
}

fn library_package(
    name: &'static str,
    dependencies: Vec<(&'static str, Option<&'static str>, bool)>,
) -> FixturePackage<'static> {
    FixturePackage {
        name,
        folder: format!("crates/{name}"),
        dependencies,
    }
}

fn expected_paths_with(closure_folders: &[&str]) -> Vec<String> {
    let mut expected_paths: Vec<String> = closure_folders
        .iter()
        .chain(ADDITIONAL_MODEL_LOADING_PATHS.iter())
        .map(|watched_path| (*watched_path).to_owned())
        .collect();
    expected_paths.sort();
    expected_paths.dedup();
    expected_paths
}

#[test]
fn should_compute_sorted_deduplicated_worker_local_closure_and_additional_paths() {
    let closure_metadata = metadata_document_for(&[
        worker_package(vec![
            ("model-serving", None, true),
            ("speech", Some("normal"), true),
            ("test-harness", Some("dev"), true),
            ("serde_json", None, false),
        ]),
        library_package(
            "model-serving",
            vec![("qwen35", None, true), ("memory-policy", None, true)],
        ),
        library_package("speech", vec![("memory-policy", None, true)]),
        library_package("qwen35", vec![("native-identity", Some("build"), true)]),
        library_package("native-identity", Vec::new()),
        library_package("memory-policy", Vec::new()),
        library_package("test-harness", Vec::new()),
        library_package("download-catalog", Vec::new()),
    ]);
    let watched_paths = model_loading_paths(&closure_metadata, Path::new(REPOSITORY_ROOT))
        .expect("worker dependency closure resolves");

    assert_eq!(
        watched_paths,
        expected_paths_with(&[
            "apps/inference-worker",
            "crates/memory-policy",
            "crates/model-serving",
            "crates/native-identity",
            "crates/qwen35",
            "crates/speech",
        ])
    );
}

#[test]
fn should_fail_closed_on_missing_worker_outside_packages_or_unknown_dependency_kinds() {
    let missing_worker = metadata_document_for(&[library_package("qwen35", Vec::new())]);
    assert!(
        model_loading_paths(&missing_worker, Path::new(REPOSITORY_ROOT))
            .expect_err("missing worker must fail")
            .contains("reason=worker-package-missing")
    );

    let unknown_kind = metadata_document_for(&[worker_package(vec![(
        "qwen35",
        Some("optional-later"),
        true,
    )])]);
    assert!(
        model_loading_paths(&unknown_kind, Path::new(REPOSITORY_ROOT))
            .expect_err("unknown dependency kind must fail")
            .contains("reason=unknown-dependency-kind")
    );

    let non_text_kind = format!(
        "{{\"packages\":[{{\"name\":\"astronomical-inference-worker\",\"manifest_path\":\"{REPOSITORY_ROOT}/apps/inference-worker/Cargo.toml\",\"dependencies\":[{{\"name\":\"qwen35\",\"kind\":5,\"path\":\"{REPOSITORY_ROOT}/crates/qwen35\"}}]}}]}}"
    );
    assert!(
        model_loading_paths(&non_text_kind, Path::new(REPOSITORY_ROOT))
            .expect_err("numeric kind must fail")
            .contains("reason=unknown-dependency-kind kind=unreadable")
    );

    let outside_repo = metadata_document_for(&[worker_package(Vec::new())]);
    assert!(
        model_loading_paths(&outside_repo, Path::new("/another/repository"))
            .expect_err("package outside repo must fail")
            .contains("reason=package-outside-repository")
    );

    let outside_workspace =
        metadata_document_for(&[worker_package(vec![("vendored-sibling", None, true)])]);
    assert!(
        model_loading_paths(&outside_workspace, Path::new(REPOSITORY_ROOT))
            .expect_err("local dep outside workspace must fail")
            .contains("reason=local-dependency-not-in-workspace package=vendored-sibling")
    );
}

#[test]
fn should_fail_closed_on_malformed_or_incomplete_cargo_metadata() {
    let missing_name = format!(
        "{{\"packages\":[{{\"manifest_path\":\"{REPOSITORY_ROOT}/apps/inference-worker/Cargo.toml\",\"dependencies\":[]}}]}}"
    );
    let missing_dependencies = format!(
        "{{\"packages\":[{{\"name\":\"astronomical-inference-worker\",\"manifest_path\":\"{REPOSITORY_ROOT}/apps/inference-worker/Cargo.toml\"}}]}}"
    );

    for (malformed_metadata, expected_reason) in [
        ("not json", "reason=metadata-not-json"),
        ("{}", "reason=metadata-without-packages"),
        (
            missing_name.as_str(),
            "reason=metadata-missing-field field=name",
        ),
        (
            missing_dependencies.as_str(),
            "reason=package-without-dependencies",
        ),
    ] {
        let failure_message = model_loading_paths(malformed_metadata, Path::new(REPOSITORY_ROOT))
            .expect_err("malformed metadata must fail closed");
        assert!(
            failure_message.contains(expected_reason),
            "{failure_message}"
        );
    }
}

#[test]
fn should_parse_previous_tag_and_filter_version_only_cargo_toml_bumps() {
    assert_eq!(parse_previous_tag(&["v0.2.118".to_owned()]), Ok("v0.2.118"));
    for invalid_tag_arguments in [
        vec![],
        vec!["v0.2.117".to_owned(), "v0.2.118".to_owned()],
        vec!["--since".to_owned()],
        vec![String::new()],
    ] {
        assert!(parse_previous_tag(&invalid_tag_arguments).is_err());
    }

    assert!(!watched_paths_changed(&[], false));
    assert!(!watched_paths_changed(&["Cargo.toml".to_owned()], true));
    assert!(watched_paths_changed(&["Cargo.toml".to_owned()], false));
    assert!(watched_paths_changed(
        &[
            "Cargo.toml".to_owned(),
            "crates/families/text/qwen35/src/lib.rs".to_owned(),
        ],
        true,
    ));
    assert!(ADDITIONAL_MODEL_LOADING_PATHS.contains(&"registry/draft_vocabulary"));
    assert!(!ADDITIONAL_MODEL_LOADING_PATHS.contains(&"registry"));
}
