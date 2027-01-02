use std::collections::{BTreeMap, BTreeSet};

use super::selection::{RustTestSelection, select_rust_tests};
use super::workspace_graph_tests::fictional_graph;

fn names(values: &[&str]) -> BTreeSet<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

fn readers() -> BTreeMap<String, BTreeSet<String>> {
    BTreeMap::from([
        ("registry/catalog.json".to_owned(), names(&["engine"])),
        (
            "apps/thin-talk/Tests/Fixtures".to_owned(),
            names(&["daemon"]),
        ),
    ])
}

/// The lanes test every package but the tool.
fn lane_packages() -> BTreeSet<String> {
    names(&["core", "daemon", "e2e", "engine"])
}

fn select(changed: &[&str]) -> RustTestSelection {
    select_with_lockfiles(changed, None, None)
}

fn select_with_lockfiles(
    changed: &[&str],
    base_lockfile_text: Option<&str>,
    head_lockfile_text: Option<&str>,
) -> RustTestSelection {
    let changed_paths: Vec<String> = changed.iter().map(|path| (*path).to_owned()).collect();
    select_rust_tests(
        &changed_paths,
        &fictional_graph(),
        &readers(),
        &lane_packages(),
        false,
        base_lockfile_text,
        head_lockfile_text,
    )
}

#[test]
fn should_select_a_changed_package_and_everything_that_depends_on_it() {
    assert_eq!(
        select(&["crates/engine/src/lib.rs"]),
        RustTestSelection::Packages(names(&["daemon", "e2e", "engine"]))
    );
}

#[test]
fn should_select_the_readers_of_a_file_outside_every_package() {
    assert_eq!(
        select(&["registry/catalog.json"]),
        RustTestSelection::Packages(names(&["daemon", "e2e", "engine"]))
    );
    assert_eq!(
        select(&["apps/thin-talk/Tests/Fixtures/status.json"]),
        RustTestSelection::Packages(names(&["daemon", "e2e"]))
    );
}

#[test]
fn should_select_nothing_for_swift_web_and_static_changes_no_package_reads() {
    assert_eq!(
        select(&[
            "apps/thin-talk/Sources/View.swift",
            "apps/astronomical-menu/Sources/Menu.swift",
            "docs/guide.md",
            "site/index.html"
        ]),
        RustTestSelection::Packages(BTreeSet::new())
    );
}

#[test]
fn should_leave_out_a_package_the_lanes_do_not_test() {
    assert_eq!(
        select(&["tools/tool/src/main.rs"]),
        RustTestSelection::Packages(BTreeSet::new())
    );
}

#[test]
fn should_select_nothing_for_non_ci_workflows_and_policy_scripts_while_ci_yml_and_actions_select_all()
 {
    assert_eq!(
        select(&[
            ".github/workflows/standalone-daemon-build.yml",
            ".github/workflows/notices-freshness.yml",
            ".github/scripts/pull-request-issue-compliance.js",
            ".github/nightly-reports/linux-workspace.md",
        ]),
        RustTestSelection::Packages(BTreeSet::new())
    );
    for unplaced_ci_path in [
        ".github/workflows/ci.yml",
        ".github/actions/astronomical-cache/action.yml",
    ] {
        assert!(
            matches!(select(&[unplaced_ci_path]), RustTestSelection::All { .. }),
            "{unplaced_ci_path}"
        );
    }
}

#[test]
fn should_select_everything_for_a_manifest_a_workspace_setting_or_an_unplaced_path() {
    for changed_path in [
        "Cargo.lock",
        "Cargo.toml",
        "crates/removed/Cargo.toml",
        ".cargo/config.toml",
        "rust-toolchain.toml",
        "third-party/pins/mlx.cmake",
        ".github/workflows/ci.yml",
        "unknown/file.txt",
    ] {
        assert!(
            matches!(select(&[changed_path]), RustTestSelection::All { .. }),
            "{changed_path}"
        );
    }
}

#[test]
fn should_select_an_edited_member_manifest_and_its_dependents() {
    assert_eq!(
        select(&["crates/engine/Cargo.toml"]),
        RustTestSelection::Packages(names(&["daemon", "e2e", "engine"]))
    );
    assert_eq!(
        select(&["tools/tool/Cargo.toml"]),
        RustTestSelection::Packages(BTreeSet::new())
    );
}

#[test]
fn should_select_only_packages_a_lockfile_change_reaches_and_their_dependents() {
    let base_lockfile = r#"
[[package]]
name = "dep-shared"
version = "1.0.0"

[[package]]
name = "dep-tool"
version = "1.0.0"

[[package]]
name = "core"
version = "0.1.0"

[[package]]
name = "engine"
version = "0.1.0"
dependencies = [
 "core",
 "dep-shared",
]

[[package]]
name = "daemon"
version = "0.1.0"
dependencies = [
 "engine",
]

[[package]]
name = "e2e"
version = "0.1.0"
dependencies = [
 "daemon",
]

[[package]]
name = "tool"
version = "0.1.0"
dependencies = [
 "dep-tool",
]
"#;
    let engine_bumped_lockfile = base_lockfile.replace(
        "name = \"dep-shared\"\nversion = \"1.0.0\"",
        "name = \"dep-shared\"\nversion = \"1.1.0\"",
    );
    assert_eq!(
        select_with_lockfiles(
            &["Cargo.lock"],
            Some(base_lockfile),
            Some(&engine_bumped_lockfile),
        ),
        RustTestSelection::Packages(names(&["daemon", "e2e", "engine"]))
    );

    let tool_bumped_lockfile = base_lockfile.replace(
        "name = \"dep-tool\"\nversion = \"1.0.0\"",
        "name = \"dep-tool\"\nversion = \"1.1.0\"",
    );
    assert_eq!(
        select_with_lockfiles(
            &["Cargo.lock"],
            Some(base_lockfile),
            Some(&tool_bumped_lockfile),
        ),
        RustTestSelection::Packages(BTreeSet::new())
    );
}

#[test]
fn should_select_nothing_when_a_lockfile_change_reaches_no_workspace_package() {
    let base_lockfile = r#"
[[package]]
name = "core"
version = "0.1.0"

[[package]]
name = "engine"
version = "0.1.0"

[[package]]
name = "daemon"
version = "0.1.0"

[[package]]
name = "e2e"
version = "0.1.0"

[[package]]
name = "tool"
version = "0.1.0"

[[package]]
name = "unrelated-crate"
version = "1.0.0"
"#;
    let head_lockfile = base_lockfile.replace("version = \"1.0.0\"", "version = \"1.0.1\"");
    assert_eq!(
        select_with_lockfiles(&["Cargo.lock"], Some(base_lockfile), Some(&head_lockfile)),
        RustTestSelection::Packages(BTreeSet::new())
    );
}

#[test]
fn should_fail_safe_to_all_when_lockfile_is_unreadable_or_missing_a_package() {
    let incomplete_lockfile = r#"
[[package]]
name = "core"
version = "0.1.0"
"#;
    assert!(matches!(
        select_with_lockfiles(&["Cargo.lock"], None, Some(incomplete_lockfile)),
        RustTestSelection::All { .. }
    ));
    assert!(matches!(
        select_with_lockfiles(&["Cargo.lock"], Some(incomplete_lockfile), None),
        RustTestSelection::All { .. }
    ));
    // A package present in the workspace graph but absent from the lockfile
    // counts as reached, so it safely selects that package and its dependents.
    assert_eq!(
        select_with_lockfiles(
            &["Cargo.lock"],
            Some(incomplete_lockfile),
            Some(incomplete_lockfile),
        ),
        RustTestSelection::Packages(names(&["daemon", "e2e", "engine"]))
    );
}

#[test]
fn should_select_everything_when_native_inputs_changed() {
    let changed_paths = vec!["crates/core/src/lib.rs".to_owned()];
    assert!(matches!(
        select_rust_tests(
            &changed_paths,
            &fictional_graph(),
            &readers(),
            &lane_packages(),
            true,
            None,
            None,
        ),
        RustTestSelection::All { .. }
    ));
}

#[test]
fn should_select_nothing_for_an_empty_change() {
    assert_eq!(select(&[]), RustTestSelection::Packages(BTreeSet::new()));
}

#[test]
fn should_select_nothing_for_a_release_speed_ledger_only_xtask_reads() {
    assert_eq!(
        select(&["registry/release_speed/0.2.140.json"]),
        RustTestSelection::Packages(BTreeSet::new())
    );
    assert_eq!(
        select(&[
            "registry/release_speed/reference_set.json",
            "crates/engine/src/lib.rs",
        ]),
        RustTestSelection::Packages(names(&["daemon", "e2e", "engine"]))
    );
}

#[test]
fn should_still_select_everything_for_other_unplaced_registry_data() {
    assert!(matches!(
        select(&["registry/release_speedometer/0.2.140.json"]),
        RustTestSelection::All { .. }
    ));
    assert!(matches!(
        select(&["registry/unknown.json"]),
        RustTestSelection::All { .. }
    ));
}

#[test]
fn should_select_a_package_that_starts_reading_the_release_speed_ledgers() {
    let mut readers_with_ledger = readers();
    readers_with_ledger.insert("registry/release_speed".to_owned(), names(&["engine"]));
    let changed_paths = vec!["registry/release_speed/0.2.140.json".to_owned()];
    assert_eq!(
        select_rust_tests(
            &changed_paths,
            &fictional_graph(),
            &readers_with_ledger,
            &lane_packages(),
            false,
            None,
            None,
        ),
        RustTestSelection::Packages(names(&["daemon", "e2e", "engine"]))
    );
}
