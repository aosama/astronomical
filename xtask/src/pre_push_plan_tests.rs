use crate::pre_push_plan::{PrePushPlan, plan_for_changed_paths, pushed_local_object_ids};

/// Positive: static-only and release-speed ledger pushes skip both code-shape
/// ratchets and cargo verify.
#[test]
fn should_skip_heavy_pre_push_checks_for_static_and_speed_ledger_pushes() {
    let appcast_plan =
        plan_for_changed_paths(&["site/appcast.xml".to_owned(), "README.md".to_owned()]);
    assert_eq!(appcast_plan, PrePushPlan::skip_all("static-only-changes"));

    let ledger_plan = plan_for_changed_paths(&["registry/release_speed/0.2.153.json".to_owned()]);
    assert_eq!(ledger_plan, PrePushPlan::skip_all("static-only-changes"));
}

/// Boundary: non-static pushes without code-shape inputs skip CRAP/duplication
/// while keeping `cargo verify`; Rust, Swift, TypeScript, and baseline edits
/// run every check.
#[test]
fn should_skip_only_code_shape_when_no_ratchet_inputs_changed_and_run_all_on_source_edits() {
    let version_bump_plan = plan_for_changed_paths(&[
        "Cargo.toml".to_owned(),
        "Cargo.lock".to_owned(),
        "third-party/RUST_DEPENDENCY_NOTICES.digest".to_owned(),
    ]);
    assert_eq!(
        version_bump_plan,
        PrePushPlan::cargo_verify_only("no-code-shape-source-changes")
    );

    let catalog_plan = plan_for_changed_paths(&["registry/download_catalog.json".to_owned()]);
    assert_eq!(
        catalog_plan,
        PrePushPlan::cargo_verify_only("no-code-shape-source-changes")
    );

    for code_shape_path in [
        "xtask/src/pre_push_plan.rs",
        "apps/thin-talk/Sources/ThinTalkCanvas/SessionBridgeOperation.swift",
        "apps/thin-talk/web/src/ChatController.ts",
        "duplication-baseline.json",
    ] {
        let source_edit_plan =
            plan_for_changed_paths(&["README.md".to_owned(), code_shape_path.to_owned()]);
        assert_eq!(
            source_edit_plan,
            PrePushPlan::run_all(),
            "{code_shape_path}"
        );
    }
}

/// Negative: an empty path list and malformed stdin lines fail closed, while
/// well-formed branch deletions are ignored.
#[test]
fn should_fail_closed_on_empty_paths_or_malformed_stdin_and_ignore_deletions() {
    assert_eq!(plan_for_changed_paths(&[]), PrePushPlan::run_all());

    let valid_stdin = "\
refs/heads/deleted 0000000000000000000000000000000000000000 refs/heads/deleted 1111111111111111111111111111111111111111
refs/tags/v0.2.153 c762209d1d056cbda089bfa2f290d2c95c55b179 refs/tags/v0.2.153 0000000000000000000000000000000000000000
";
    assert_eq!(
        pushed_local_object_ids(valid_stdin),
        Some(vec!["c762209d1d056cbda089bfa2f290d2c95c55b179".to_owned()])
    );
    assert_eq!(pushed_local_object_ids("malformed line\n"), None);
}
