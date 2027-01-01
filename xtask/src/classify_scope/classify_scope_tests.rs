use crate::classify_scope::{
    ChangeScopeVerdict, CiEvent, classify_change_scope, fail_safe_verdict,
    is_github_actions_cache_input_path, is_notices_freshness_input_path,
    is_opencode_plugin_check_input_path, is_static_only_path, is_swift_node_input_path,
    may_reuse_verified_tree, verdict_for_verified_tree,
};

fn paths(changed_paths: &[&str]) -> Vec<String> {
    changed_paths
        .iter()
        .map(|changed_path| (*changed_path).to_owned())
        .collect()
}

fn pull_request_verdict(changed_paths: &[&str]) -> ChangeScopeVerdict {
    classify_change_scope(CiEvent::PullRequest, &paths(changed_paths), false, false)
}

fn verdict_summary(
    event: CiEvent,
    changed_paths: &[&str],
    native_inputs_changed: bool,
) -> (bool, bool, bool, String, usize) {
    let scope_verdict =
        classify_change_scope(event, &paths(changed_paths), native_inputs_changed, false);
    (
        scope_verdict.code_changed,
        scope_verdict.native_inputs_changed,
        scope_verdict.macos_verification_required,
        scope_verdict.classification,
        scope_verdict.changed_file_count,
    )
}

#[test]
fn should_classify_static_only_and_housekeeping_paths_while_rejecting_lookalikes() {
    for static_path in [
        "site/index.html",
        "site/guides/deep/page.html",
        "docs/anything.md",
        ".github/assets/banner.png",
        ".github/workflows/pages.yml",
        ".gitignore",
        "apps/thin-talk/web/.gitignore",
        ".github/dependabot.yml",
    ] {
        assert!(is_static_only_path(static_path), "{static_path}");
    }

    for non_static_path in [
        ".github/workflows/ci.yml",
        "tier-pyramid-baseline.json",
        "docs/readme.txt",
        ".gitignored",
        "src/not.gitignore",
        ".gitattributes",
        ".github/dependabot.yml.bak",
    ] {
        assert!(!is_static_only_path(non_static_path), "{non_static_path}");
    }
}

#[test]
fn should_classify_core_change_scopes_across_static_code_and_native_inputs() {
    assert_eq!(
        verdict_summary(CiEvent::PullRequest, &["README.md", "site/a.html"], false),
        (false, false, false, "static_only".to_owned(), 2)
    );
    for event in [CiEvent::PullRequest, CiEvent::Push] {
        assert_eq!(
            verdict_summary(event, &["crates/foundation/config/src/lib.rs"], false),
            (true, false, true, "code_or_build".to_owned(), 1)
        );
    }
    assert_eq!(
        verdict_summary(
            CiEvent::PullRequest,
            &["README.md", "apps/daemon/src/main.rs"],
            false
        ),
        (true, false, true, "code_or_build".to_owned(), 2)
    );
    assert_eq!(
        verdict_summary(
            CiEvent::Push,
            &["third-party/pins/mlx.cmake", "README.md"],
            true
        ),
        (true, true, true, "native_inputs".to_owned(), 2)
    );
}

#[test]
fn should_handle_version_only_bumps_manual_dispatch_and_unknown_history() {
    let lock_and_manifest = paths(&["Cargo.toml", "Cargo.lock"]);
    let proven_bump = classify_change_scope(CiEvent::PullRequest, &lock_and_manifest, false, true);
    assert!(!proven_bump.macos_verification_required);
    assert!(proven_bump.notices_inputs_changed);
    assert_eq!(proven_bump.classification, "version_only_bump");

    let unproven_bump =
        classify_change_scope(CiEvent::PullRequest, &lock_and_manifest, false, false);
    assert!(unproven_bump.macos_verification_required);
    assert_eq!(unproven_bump.classification, "code_or_build");

    let manual_verdict = classify_change_scope(CiEvent::WorkflowDispatch, &[], false, true);
    assert!(manual_verdict.code_changed);
    assert!(!manual_verdict.native_inputs_changed);
    assert!(manual_verdict.macos_verification_required);
    assert_eq!(manual_verdict.classification, "manual_run");
    assert_eq!(manual_verdict.changed_file_count, 0);

    // Pinned by the CI coordination contract journey: an unresolvable range
    // must force code_changed true — deriving it from an empty path list
    // once silently closed the verification gate.
    let unknown_verdict = fail_safe_verdict();
    assert!(unknown_verdict.code_changed);
    assert!(unknown_verdict.native_inputs_changed);
    assert!(unknown_verdict.macos_verification_required);
    assert!(unknown_verdict.notices_inputs_changed);
    assert_eq!(unknown_verdict.classification, "unknown_history");
    assert_eq!(unknown_verdict.changed_file_count, 0);
}

#[test]
fn should_flag_notices_freshness_inputs_only_when_notices_sources_or_manual_run_change() {
    for notices_input_path in [
        "Cargo.lock",
        "third-party/tool-pins/Cargo.toml",
        "third-party/about.toml",
        "third-party/rust-dependency-notices.hbs",
        "third-party/RUST_DEPENDENCY_NOTICES",
        "third-party/RUST_DEPENDENCY_NOTICES.digest",
    ] {
        assert!(
            is_notices_freshness_input_path(notices_input_path),
            "{notices_input_path} must trigger the notices freshness lane"
        );
    }

    // The Dependabot `rust-dependencies` group bump that merged green and
    // turned the nightly notices check red touched exactly these two files.
    let lockfile_bump_paths = paths(&["Cargo.lock", "crates/foundation/config/Cargo.toml"]);
    let non_notices_paths = paths(&[
        "crates/foundation/config/Cargo.toml",
        "apps/daemon/src/main.rs",
        "Cargo.toml",
        "xtask/Cargo.lock",
        "third-party/tool-pins/lib.rs",
        "docs/Cargo.lock.md",
    ]);
    for event in [CiEvent::PullRequest, CiEvent::Push] {
        assert!(
            classify_change_scope(event, &lockfile_bump_paths, false, false).notices_inputs_changed
        );
        // Workspace crates are private to cargo-about, so their manifests and
        // sources cannot change the notices text without also moving Cargo.lock.
        assert!(
            !classify_change_scope(event, &non_notices_paths, false, false).notices_inputs_changed
        );
    }

    assert!(!pull_request_verdict(&[]).notices_inputs_changed);
    assert!(
        classify_change_scope(CiEvent::WorkflowDispatch, &[], false, false).notices_inputs_changed
    );
}

#[test]
fn should_classify_github_actions_cache_key_inputs_versus_ordinary_workspace_files() {
    for cache_key_input_path in [
        "Cargo.lock",
        "rust-toolchain.toml",
        "third-party/tool-pins/Cargo.toml",
        "third-party/native-dependency-manifest.cmake",
        "third-party/pins/mlx.cmake",
        "crates/hardware/neural-engine/build.rs",
        "crates/hardware/neural-engine/native/core_ai_bridge.swift",
        ".github/workflows/ci.yml",
        ".github/actions/astronomical-cache/action.yml",
        "apps/astronomical-menu/Sources/Menu.swift",
        "apps/astronomical-menu/Package.resolved",
        "apps/thin-talk/Tests/Canvas.swift",
        "apps/thin-talk/web/package-lock.json",
    ] {
        assert!(
            is_github_actions_cache_input_path(cache_key_input_path),
            "{cache_key_input_path}"
        );
    }

    for ordinary_workspace_path in [
        "crates/serving/model-serving/src/lib.rs",
        "apps/daemon/src/main.rs",
        "apps/daemon-observatory/console/console.js",
        "third-party/about.toml",
        "Cargo.toml",
        ".cargo/config.toml",
        "xtask/src/main.rs",
        "crates/foundation/native-build/src/identity.rs",
        "verification/test-harness/src/lib.rs",
    ] {
        assert!(
            !is_github_actions_cache_input_path(ordinary_workspace_path),
            "{ordinary_workspace_path}"
        );
    }
}

#[test]
fn should_reuse_a_verified_tree_only_on_eligible_pushes_and_skip_only_macos_lanes() {
    let code_only_paths = paths(&["crates/foundation/config/src/lib.rs", "README.md"]);
    let code_only_verdict = classify_change_scope(CiEvent::Push, &code_only_paths, false, false);
    assert!(may_reuse_verified_tree(
        CiEvent::Push,
        &code_only_verdict,
        &code_only_paths
    ));

    for non_push_event in [CiEvent::PullRequest, CiEvent::WorkflowDispatch] {
        assert!(!may_reuse_verified_tree(
            non_push_event,
            &code_only_verdict,
            &code_only_paths
        ));
    }

    let lockfile_push_paths = paths(&["crates/foundation/config/src/lib.rs", "Cargo.lock"]);
    let lockfile_push_verdict =
        classify_change_scope(CiEvent::Push, &lockfile_push_paths, false, false);
    assert!(!may_reuse_verified_tree(
        CiEvent::Push,
        &lockfile_push_verdict,
        &lockfile_push_paths
    ));

    let native_push_paths = paths(&["crates/hardware/runtime-integration/native/shim.c"]);
    let native_push_verdict = classify_change_scope(CiEvent::Push, &native_push_paths, true, false);
    assert!(!may_reuse_verified_tree(
        CiEvent::Push,
        &native_push_verdict,
        &native_push_paths
    ));

    let static_push_paths = paths(&["README.md"]);
    let static_push_verdict =
        classify_change_scope(CiEvent::Push, &static_push_paths, false, false);
    assert!(!may_reuse_verified_tree(
        CiEvent::Push,
        &static_push_verdict,
        &static_push_paths
    ));

    let reused_verdict = verdict_for_verified_tree(lockfile_push_verdict);
    assert!(!reused_verdict.macos_verification_required);
    assert!(!reused_verdict.swift_node_required);
    assert!(reused_verdict.code_changed);
    assert!(reused_verdict.notices_inputs_changed);
    assert_eq!(reused_verdict.classification, "already_verified_tree");
    assert_eq!(reused_verdict.changed_file_count, 2);
}

#[test]
fn should_classify_swift_and_node_inputs_and_gate_the_swift_node_lane_by_event() {
    for swift_node_input in [
        "apps/astronomical-menu/Sources/AstronomicalMenuCore/Menu.swift",
        "apps/astronomical-menu/Tests/AstronomicalMenuContractTests/Fixtures/full.json",
        "apps/thin-talk/web/src/app.ts",
        "apps/daemon-observatory/console/console.js",
        "scripts/internal/render-macos-app-icon.swift",
        "site/schemas/config/v1/astronomical-config.schema.json",
        ".node-version",
        ".github/workflows/ci.yml",
        ".github/actions/assert-pinned-xcode/action.yml",
    ] {
        assert!(is_swift_node_input_path(swift_node_input));
    }
    for rust_or_lock_path in [
        "crates/serving/model-serving/src/lib.rs",
        "apps/daemon/src/main.rs",
        "apps/daemon/tests/rest_api/application/contracts.rs",
        "apps/astronomical-cli/src/main.rs",
        "Cargo.lock",
        "xtask/src/main.rs",
    ] {
        assert!(!is_swift_node_input_path(rust_or_lock_path));
    }

    let rust_only_pr = pull_request_verdict(&["crates/foundation/config/src/lib.rs"]);
    assert!(rust_only_pr.macos_verification_required);
    assert!(!rust_only_pr.swift_node_required);

    let mixed_pr = pull_request_verdict(&[
        "crates/foundation/config/src/lib.rs",
        "apps/daemon-observatory/console/console.js",
    ]);
    assert!(mixed_pr.swift_node_required);

    // Only a full default-branch run saves the SwiftPM entries of the github_actions_cache.
    let rust_only_push = classify_change_scope(
        CiEvent::Push,
        &paths(&["crates/foundation/config/src/lib.rs"]),
        false,
        false,
    );
    assert!(rust_only_push.macos_verification_required);
    assert!(rust_only_push.swift_node_required);

    let bump_paths = paths(&["Cargo.toml", "Cargo.lock"]);
    let docs_paths = paths(&["apps/thin-talk/README.md"]);
    for event in [CiEvent::PullRequest, CiEvent::Push] {
        assert!(!classify_change_scope(event, &bump_paths, false, true).swift_node_required);
        assert!(!classify_change_scope(event, &docs_paths, false, false).swift_node_required);
    }
    assert!(fail_safe_verdict().swift_node_required);
    assert!(
        classify_change_scope(CiEvent::WorkflowDispatch, &[], false, false).swift_node_required
    );
}

#[test]
fn should_isolate_download_catalog_edits_into_the_catalog_lane_unless_code_also_changes() {
    for catalog_only_case in [
        &["registry/download_catalog.json"][..],
        &[
            "registry/download_catalog.json",
            "README.md",
            "site/index.html",
        ],
        &[
            "registry/download_catalog.json",
            "crates/tooling/download-catalog/src/download_catalog_tests.rs",
        ],
        &[
            "registry/download_catalog.json",
            "crates/tooling/download-catalog/tests/qwen4_entry.rs",
        ],
    ] {
        let catalog_verdict = pull_request_verdict(catalog_only_case);
        assert_eq!(catalog_verdict.classification, "catalog_only");
        assert!(catalog_verdict.code_changed);
        assert!(catalog_verdict.catalog_check_required);
        assert!(!catalog_verdict.macos_verification_required);
        assert!(!catalog_verdict.swift_node_required);
    }

    for catalog_and_code_case in [
        &[
            "registry/download_catalog.json",
            "apps/daemon/src/library/catalog.rs",
        ][..],
        &["crates/tooling/download-catalog/src/download_catalog.rs"],
    ] {
        let combined_verdict = pull_request_verdict(catalog_and_code_case);
        assert_eq!(combined_verdict.classification, "code_or_build");
        assert!(combined_verdict.macos_verification_required);
        assert!(combined_verdict.catalog_check_required);
    }

    assert!(!pull_request_verdict(&["README.md"]).catalog_check_required);
    let other_registry_verdict = pull_request_verdict(&["registry/e2e_test_model_names.json"]);
    assert!(!other_registry_verdict.catalog_check_required);
    assert!(other_registry_verdict.macos_verification_required);
    assert!(
        classify_change_scope(CiEvent::WorkflowDispatch, &[], false, false).catalog_check_required
    );
}

#[test]
fn should_classify_opencode_plugin_inputs_and_gate_the_plugin_lane_across_events() {
    for plugin_input_path in [
        "integrations/opencode/tests/unit/x.test.mjs",
        "crates/contracts/rest-contract/fixtures/openai_model_list.json",
        ".node-version",
    ] {
        assert!(is_opencode_plugin_check_input_path(plugin_input_path));
    }
    for non_plugin_path in [
        "integrations/opencode",
        "crates/contracts/rest-contract/src/lib.rs",
        ".github/workflows/pages.yml",
    ] {
        assert!(!is_opencode_plugin_check_input_path(non_plugin_path));
    }

    for event in [CiEvent::PullRequest, CiEvent::Push] {
        let plugin_only_verdict = classify_change_scope(
            event,
            &paths(&["integrations/opencode/src/index.ts", "site/local-api.html"]),
            false,
            false,
        );
        assert_eq!(plugin_only_verdict.classification, "opencode_plugin_only");
        assert!(plugin_only_verdict.code_changed);
        assert!(plugin_only_verdict.opencode_plugin_check_required);
        assert!(!plugin_only_verdict.macos_verification_required);
        assert!(!plugin_only_verdict.swift_node_required);
        assert!(!plugin_only_verdict.catalog_check_required);
    }

    // The plugin's README is static content, yet Prettier checks it.
    let readme_verdict = pull_request_verdict(&["integrations/opencode/README.md"]);
    assert_eq!(readme_verdict.classification, "static_only");
    assert!(readme_verdict.opencode_plugin_check_required);

    for full_lane_paths in [
        &["crates/contracts/rest-contract/fixtures/openai_model_list.json"][..],
        &[
            "integrations/opencode/src/index.ts",
            "apps/astronomical-cli/src/verbs/launch/opencode_config.rs",
        ],
    ] {
        let combined_verdict = pull_request_verdict(full_lane_paths);
        assert_eq!(combined_verdict.classification, "code_or_build");
        assert!(combined_verdict.opencode_plugin_check_required);
        assert!(combined_verdict.macos_verification_required);
    }
    assert!(pull_request_verdict(&[".node-version"]).opencode_plugin_check_required);
    assert!(pull_request_verdict(&[".github/workflows/ci.yml"]).opencode_plugin_check_required);
    assert!(
        classify_change_scope(CiEvent::WorkflowDispatch, &[], false, false)
            .opencode_plugin_check_required
    );
    assert!(fail_safe_verdict().opencode_plugin_check_required);

    assert!(!pull_request_verdict(&["README.md"]).opencode_plugin_check_required);
    assert!(
        !pull_request_verdict(&["crates/foundation/config/src/lib.rs"])
            .opencode_plugin_check_required
    );
    let neighbor_verdict = pull_request_verdict(&["integrations/opencode-other/index.ts"]);
    assert!(!neighbor_verdict.opencode_plugin_check_required);
    assert!(neighbor_verdict.macos_verification_required);
}
