use std::path::Path;

use serde_json::json;

use crate::hooks::pre_commit::plan_for_staged_paths;
use crate::host_platforms::read_workspace_metadata;
use crate::model_serving_default_features::{
    DefaultFeaturesLintPlan, InvocationMode, discover_default_features_plan, filter_plan_for_scope,
    package_clippy_command, parse_invocation_mode,
};
use crate::staged_package_scope::{
    ClippyScope, WorkspaceMember, explicit_staged_scope, workspace_members,
};
use crate::workspace_root_from_manifest_directory;

const PRE_COMMIT_HOOK_RELATIVE_PATH: &str = ".githooks/pre-commit";

#[test]
fn should_discover_all_live_default_world_and_isolated_mlx_crates_from_workspace_metadata() {
    let repository_root = workspace_root_from_manifest_directory();
    let workspace_metadata =
        read_workspace_metadata(&repository_root).expect("workspace metadata should load");

    let discovered_plan =
        discover_default_features_plan(&workspace_metadata, &[]).expect("discovery should pass");

    for expected_default_world_crate in [
        "model-primitives",
        "engine-core",
        "model-serving",
        "qwen4-hybrid",
        "inkling2",
        "flux2-klein",
        "clef",
        "kev",
        "laya",
        "kokoro",
        "phonon",
        "whisper",
    ] {
        assert!(
            discovered_plan
                .default_world_packages
                .iter()
                .any(|name| name == expected_default_world_crate),
            "expected `{expected_default_world_crate}` in default_world_packages: {:?}",
            discovered_plan.default_world_packages
        );
    }
    assert_eq!(discovered_plan.isolated_mlx_packages, Vec::<String>::new());
    for non_default_features_crate in [
        "memory-policy",
        "bonsai-ane",
        "astronomical-daemon",
        "xtask",
    ] {
        assert!(
            !discovered_plan
                .default_world_packages
                .iter()
                .any(|name| name == non_default_features_crate)
                && !discovered_plan
                    .isolated_mlx_packages
                    .iter()
                    .any(|name| name == non_default_features_crate),
            "`{non_default_features_crate}` must not enter the default-features lint plan"
        );
    }
}

#[test]
fn should_isolate_crates_that_enable_mlx_in_default_features_or_required_dependencies() {
    let synthetic_metadata = json!({
        "workspace_root": "/repo",
        "packages": [
            {
                "name": "clean-family",
                "manifest_path": "/repo/crates/families/text/clean-family/Cargo.toml",
                "features": { "default": [], "direct-mlx": ["dep:mlx-bridge"] },
                "dependencies": [
                    { "name": "mlx-bridge", "optional": true, "features": [] },
                    { "name": "test-helper", "kind": "dev", "optional": false, "features": ["direct-mlx"] }
                ]
            },
            {
                "name": "default-on-family",
                "manifest_path": "/repo/crates/families/text/default-on-family/Cargo.toml",
                "features": { "default": ["clean-family?/direct-mlx"], "direct-mlx": [] },
                "dependencies": []
            },
            {
                "name": "probe-tool",
                "manifest_path": "/repo/crates/tooling/probe-tool/Cargo.toml",
                "features": { "default": [] },
                "dependencies": [
                    { "name": "clean-family", "optional": false, "features": ["direct-mlx"] }
                ]
            },
            {
                "name": "pure-foundation",
                "manifest_path": "/repo/crates/foundation/pure-foundation/Cargo.toml",
                "features": { "default": [] },
                "dependencies": []
            },
            {
                "name": "app-worker",
                "manifest_path": "/repo/apps/worker/Cargo.toml",
                "features": { "default": ["direct-mlx"], "direct-mlx": [] },
                "dependencies": []
            }
        ]
    });

    let discovered_plan = discover_default_features_plan(&synthetic_metadata, &[])
        .expect("synthetic metadata should parse");
    assert_eq!(discovered_plan.default_world_packages, vec!["clean-family"]);
    assert_eq!(
        discovered_plan.isolated_mlx_packages,
        vec!["default-on-family", "probe-tool"]
    );

    let filtered_host_plan = discover_default_features_plan(
        &synthetic_metadata,
        &["clean-family".to_owned(), "probe-tool".to_owned()],
    )
    .expect("host-filtered discovery should parse");
    assert!(filtered_host_plan.default_world_packages.is_empty());
    assert_eq!(
        filtered_host_plan.isolated_mlx_packages,
        vec!["default-on-family"]
    );
}

#[test]
fn should_reject_malformed_metadata_and_unknown_cli_arguments() {
    assert_eq!(
        parse_invocation_mode(&[]),
        Ok(InvocationMode::AllDiscoveredCrates)
    );
    assert_eq!(
        parse_invocation_mode(&["--staged".to_owned()]),
        Ok(InvocationMode::StagedOnly)
    );
    assert!(parse_invocation_mode(&["--unknown".to_owned()]).is_err());
    assert!(parse_invocation_mode(&["--staged".to_owned(), "--extra".to_owned()]).is_err());

    assert!(discover_default_features_plan(&json!({}), &[]).is_err());
    assert!(discover_default_features_plan(&json!({ "workspace_root": "/repo" }), &[]).is_err());
    assert!(
        discover_default_features_plan(
            &json!({ "workspace_root": "/repo", "packages": [{ "name": "broken" }] }),
            &[],
        )
        .is_err()
    );
}

#[test]
fn should_narrow_lint_plan_to_staged_crates_and_keep_full_plan_on_workspace_wide_edits() {
    let members = vec![
        WorkspaceMember {
            name: "inkling2".to_owned(),
            directory: "crates/families/text/inkling2".to_owned(),
        },
        WorkspaceMember {
            name: "memory-policy".to_owned(),
            directory: "crates/foundation/memory-policy".to_owned(),
        },
        WorkspaceMember {
            name: "isolated-mlx-tool".to_owned(),
            directory: "crates/tooling/isolated-mlx-tool".to_owned(),
        },
    ];
    let full_plan = DefaultFeaturesLintPlan {
        default_world_packages: vec!["inkling2".to_owned(), "model-serving".to_owned()],
        isolated_mlx_packages: vec!["isolated-mlx-tool".to_owned()],
    };

    let single_crate_scope = explicit_staged_scope(
        &["crates/families/text/inkling2/src/lib.rs".to_owned()],
        &members,
    );
    let narrowed_plan = filter_plan_for_scope(&full_plan, &single_crate_scope);
    assert_eq!(narrowed_plan.default_world_packages, vec!["inkling2"]);
    assert!(narrowed_plan.isolated_mlx_packages.is_empty());

    let non_mlx_scope = explicit_staged_scope(
        &["crates/foundation/memory-policy/src/lib.rs".to_owned()],
        &members,
    );
    assert!(filter_plan_for_scope(&full_plan, &non_mlx_scope).is_empty());

    let docs_only_scope = explicit_staged_scope(&["README.md".to_owned()], &members);
    assert!(filter_plan_for_scope(&full_plan, &docs_only_scope).is_empty());

    let manifest_scope = explicit_staged_scope(
        &["crates/families/text/inkling2/Cargo.toml".to_owned()],
        &members,
    );
    assert_eq!(manifest_scope, ClippyScope::Workspace);
    assert_eq!(
        filter_plan_for_scope(&full_plan, &manifest_scope),
        full_plan
    );
}

#[test]
fn should_format_clippy_invocation_for_selected_packages() {
    let packages = vec!["model-primitives".to_owned(), "inkling2".to_owned()];
    let clippy_command = package_clippy_command(Path::new("/workspace"), &packages);
    let clippy_arguments: Vec<_> = clippy_command.get_args().collect();
    assert_eq!(
        clippy_arguments,
        [
            "clippy",
            "-p",
            "model-primitives",
            "-p",
            "inkling2",
            "--all-targets"
        ]
    );
}

#[test]
fn should_match_every_discovered_default_features_crate_and_workspace_manifest_in_pre_commit_guard()
{
    let repository_root = workspace_root_from_manifest_directory();
    assert_pre_commit_hook_delegates_to_rust_runner(&repository_root);
    let workspace_metadata =
        read_workspace_metadata(&repository_root).expect("workspace metadata should load");
    let discovered_plan =
        discover_default_features_plan(&workspace_metadata, &[]).expect("discovery should pass");
    let workspace_packages = workspace_members(&repository_root)
        .expect("workspace members should resolve from cargo metadata");

    for linted_package in discovered_plan
        .default_world_packages
        .iter()
        .chain(discovered_plan.isolated_mlx_packages.iter())
    {
        let package_directory = member_directory_for_package(&workspace_packages, linted_package);
        for relative_file in ["src/lib.rs", "Cargo.toml", "src/nested/module.rs"] {
            let staged_path = format!("{package_directory}/{relative_file}");
            assert!(
                plan_for_staged_paths(std::slice::from_ref(&staged_path)).check_default_features,
                "pre-commit planner should enable default-features check for `{staged_path}` (crate `{linted_package}`)"
            );
        }
    }
    for workspace_wide_file in [
        "Cargo.toml",
        "Cargo.lock",
        "clippy.toml",
        "rust-toolchain",
        "rust-toolchain.toml",
        ".cargo/config.toml",
    ] {
        assert!(
            plan_for_staged_paths(&[workspace_wide_file.to_owned()]).check_default_features,
            "pre-commit planner should enable default-features check for `{workspace_wide_file}`"
        );
    }
}

#[test]
fn should_reject_non_crate_and_markdown_paths_in_pre_commit_guard() {
    let repository_root = workspace_root_from_manifest_directory();
    assert_pre_commit_hook_delegates_to_rust_runner(&repository_root);

    for non_matching_path in [
        "",
        "README.md",
        "apps/daemon/src/lib.rs",
        "xtask/src/main.rs",
        "site/index.html",
        "crates/serving/model-serving",
        "crates/serving/model-serving/README.md",
        "nested/crates/serving/model-serving/src/lib.rs",
    ] {
        assert!(
            !plan_for_staged_paths(&[non_matching_path.to_owned()]).check_default_features,
            "pre-commit planner should not trigger default-features check for `{non_matching_path}`"
        );
    }
}

fn assert_pre_commit_hook_delegates_to_rust_runner(repository_root: &Path) {
    let hook_path = repository_root.join(PRE_COMMIT_HOOK_RELATIVE_PATH);
    let hook_text =
        std::fs::read_to_string(&hook_path).expect("the pre-commit hook should be readable");
    assert!(
        hook_text.contains("hook pre-commit"),
        "the pre-commit hook must delegate to `xtask-checks hook pre-commit`"
    );
}

fn member_directory_for_package<'packages>(
    workspace_packages: &'packages [WorkspaceMember],
    package_name: &str,
) -> &'packages str {
    for workspace_package in workspace_packages {
        if workspace_package.name == package_name {
            return workspace_package.directory.as_str();
        }
    }
    panic!("workspace metadata did not list package `{package_name}`");
}
