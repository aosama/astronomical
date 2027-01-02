use std::collections::BTreeMap;

use crate::check_architecture_test_lanes::{
    roots_contain_rust_tests, source_contains_test_attribute, unowned_empty_lane_packages,
    validate_dedicated_ci_packages,
};
use crate::test_lanes::LaneDeclaration;

fn declarations(entries: &[(&str, &[&str])]) -> BTreeMap<String, LaneDeclaration> {
    entries
        .iter()
        .map(|(package_name, lanes)| {
            (
                (*package_name).to_owned(),
                LaneDeclaration {
                    test_lanes: lanes.iter().map(|lane| (*lane).to_owned()).collect(),
                    direct_mlx_lane_feature: None,
                },
            )
        })
        .collect()
}

#[test]
fn should_flag_tested_packages_with_empty_lanes_in_sorted_order() {
    let lane_declarations = declarations(&[
        ("covered", &["integration"]),
        ("dedicated", &[]),
        ("bindings-only", &[]),
        ("zeta-orphan", &[]),
        ("alpha-orphan", &[]),
    ]);

    let flagged = unowned_empty_lane_packages(&lane_declarations, &["dedicated"], |package_name| {
        Ok(package_name != "bindings-only")
    })
    .expect("check should succeed");

    assert_eq!(
        flagged,
        vec!["alpha-orphan".to_owned(), "zeta-orphan".to_owned()]
    );
}

#[test]
fn should_return_empty_when_no_packages_are_declared_or_propagate_io_error() {
    let empty = unowned_empty_lane_packages(&BTreeMap::new(), &[], |_| Ok(true)).unwrap();
    assert!(empty.is_empty());

    let lane_declarations = declarations(&[("broken", &[])]);
    let error = unowned_empty_lane_packages(&lane_declarations, &[], |_| {
        Err("permission denied".to_owned())
    })
    .unwrap_err();
    assert!(error.contains("permission denied"), "{error}");
}

#[test]
fn should_fail_closed_when_dedicated_ci_allowlist_is_stale_or_redundant() {
    let lane_declarations = declarations(&[("xtask", &[]), ("migrated", &["integration"])]);
    assert!(validate_dedicated_ci_packages(&lane_declarations, &["xtask"]).is_ok());

    let missing_error =
        validate_dedicated_ci_packages(&lane_declarations, &["renamed"]).unwrap_err();
    assert!(
        missing_error.contains("unknown package renamed"),
        "{missing_error}"
    );

    let redundant_error =
        validate_dedicated_ci_packages(&lane_declarations, &["migrated"]).unwrap_err();
    assert!(
        redundant_error.contains("already declares test-lanes"),
        "{redundant_error}"
    );
}

#[test]
fn should_detect_test_attributes_and_ignore_comments_and_string_literals() {
    assert!(source_contains_test_attribute(
        "#[test]\nfn should_work() {}"
    ));
    assert!(source_contains_test_attribute(
        "#[ test ]\nfn should_work() {}"
    ));
    assert!(source_contains_test_attribute(
        "#[tokio::test(start_paused = true)]\nasync fn should_work() {}"
    ));
    assert!(source_contains_test_attribute(
        "#[cfg_attr(target_os = \"macos\", test)]\nfn should_work() {}"
    ));
    assert!(source_contains_test_attribute(
        "mod inner { #[test] fn should_work() {} }"
    ));

    assert!(!source_contains_test_attribute(""));
    assert!(!source_contains_test_attribute(
        "// #[test] example in a comment\nfn helper() {}"
    ));
    assert!(!source_contains_test_attribute(
        "/// Doc comment mentioning #[tokio::test]\nfn helper() {}"
    ));
    assert!(!source_contains_test_attribute(
        "/* #[test] */ fn helper() {} // #[test]"
    ));
    assert!(!source_contains_test_attribute(
        "const EXAMPLE: &str = \"#[test]\";\nfn helper() {}"
    ));
}

#[test]
fn should_scan_nested_directories_and_custom_files_and_ignore_non_rust_files() {
    let sandbox = tempfile::tempdir().expect("tempdir should exist");
    let src_dir = sandbox.path().join("src");
    let nested_dir = src_dir.join("nested");
    std::fs::create_dir_all(&nested_dir).unwrap();
    std::fs::write(nested_dir.join("notes.txt"), "#[test]").unwrap();
    assert!(!roots_contain_rust_tests(&[sandbox.path().join("missing"), src_dir.clone()]).unwrap());

    std::fs::write(nested_dir.join("unit.rs"), "#[test] fn should_pass() {}").unwrap();
    assert!(roots_contain_rust_tests(&[src_dir]).unwrap());

    let custom_test_file = sandbox.path().join("custom_suite.rs");
    std::fs::write(&custom_test_file, "#[tokio::test] async fn should_run() {}").unwrap();
    assert!(roots_contain_rust_tests(&[custom_test_file]).unwrap());
}
