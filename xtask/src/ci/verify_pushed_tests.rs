use std::collections::{BTreeMap, BTreeSet};

use crate::rust_test_selection::workspace_graph_tests::fictional_graph;
use crate::verify_pushed::{
    VerifyPushedScope, is_workspace_wide_compile_input, select_verify_pushed_scope,
};

fn owned_paths(paths: &[&str]) -> Vec<String> {
    paths.iter().map(|path| (*path).to_owned()).collect()
}

#[test]
fn should_narrow_leaf_package_push_to_only_that_package() {
    let scope = select_verify_pushed_scope(
        &owned_paths(&["tools/tool/src/main.rs"]),
        &fictional_graph(),
        &BTreeMap::new(),
        &[],
    );

    assert_eq!(scope, VerifyPushedScope::Packages(vec!["tool".to_owned()]));
}

#[test]
fn should_widen_library_push_to_all_transitive_reverse_dependents() {
    let scope = select_verify_pushed_scope(
        &owned_paths(&["crates/engine/src/lib.rs"]),
        &fictional_graph(),
        &BTreeMap::new(),
        &[],
    );

    assert_eq!(
        scope,
        VerifyPushedScope::Packages(vec![
            "daemon".to_owned(),
            "e2e".to_owned(),
            "engine".to_owned(),
        ])
    );
}

#[test]
fn should_include_external_file_readers_even_inside_non_rust_folders() {
    let mut external_readers: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    external_readers.insert(
        ".github/workflows/ci.yml".to_owned(),
        BTreeSet::from(["tool".to_owned()]),
    );

    let scope = select_verify_pushed_scope(
        &owned_paths(&[".github/workflows/ci.yml"]),
        &fictional_graph(),
        &external_readers,
        &[],
    );

    assert_eq!(scope, VerifyPushedScope::Packages(vec!["tool".to_owned()]));
}

#[test]
fn should_skip_rust_compilation_when_only_non_rust_folders_or_ratchets_changed() {
    let scope = select_verify_pushed_scope(
        &owned_paths(&[
            "apps/astronomical-menu/Sources/Menu.swift",
            "apps/thin-talk/web/src/app.ts",
            "integrations/opencode/src/index.ts",
            ".github/workflows/ci.yml",
            ".githooks/pre-commit",
            ".agents/skills/sparkle-release/SKILL.md",
            "duplication-baseline.json",
            "README.md",
        ]),
        &fictional_graph(),
        &BTreeMap::new(),
        &[],
    );

    assert_eq!(
        scope,
        VerifyPushedScope::Skip {
            reason: "no-buildable-rust-packages-affected".to_owned(),
        }
    );
}

#[test]
fn should_exclude_packages_unbuildable_on_this_host_and_skip_when_none_remain() {
    let skipped_scope = select_verify_pushed_scope(
        &owned_paths(&["tools/tool/src/main.rs"]),
        &fictional_graph(),
        &BTreeMap::new(),
        &["tool".to_owned()],
    );
    assert_eq!(
        skipped_scope,
        VerifyPushedScope::Skip {
            reason: "no-buildable-rust-packages-affected".to_owned(),
        }
    );

    let filtered_scope = select_verify_pushed_scope(
        &owned_paths(&["apps/daemon/src/main.rs"]),
        &fictional_graph(),
        &BTreeMap::new(),
        &["e2e".to_owned()],
    );
    assert_eq!(
        filtered_scope,
        VerifyPushedScope::Packages(vec!["daemon".to_owned()])
    );
}

#[test]
fn should_fail_closed_to_workspace_on_manifests_configs_native_inputs_and_unknown_paths() {
    for global_input in [
        "Cargo.toml",
        "crates/core/Cargo.toml",
        "Cargo.lock",
        "clippy.toml",
        "rust-toolchain.toml",
        ".cargo/config.toml",
        "third-party/pins/mlx.cmake",
        "crates/hardware/runtime-integration/build.rs",
    ] {
        assert!(
            is_workspace_wide_compile_input(global_input),
            "{global_input} must be treated as a workspace-wide compile input"
        );
        let scope = select_verify_pushed_scope(
            &owned_paths(&[global_input]),
            &fictional_graph(),
            &BTreeMap::new(),
            &[],
        );
        assert!(
            matches!(scope, VerifyPushedScope::Workspace { .. }),
            "expected Workspace fallback for {global_input}, got {scope:?}"
        );
    }

    for unplaced_or_empty in [
        owned_paths(&[]),
        owned_paths(&["scripts/orphan.rs"]),
        owned_paths(&["registry/download_catalog.json"]),
    ] {
        let scope = select_verify_pushed_scope(
            &unplaced_or_empty,
            &fictional_graph(),
            &BTreeMap::new(),
            &[],
        );
        assert!(
            matches!(scope, VerifyPushedScope::Workspace { .. }),
            "expected Workspace fallback for {unplaced_or_empty:?}, got {scope:?}"
        );
    }
}
