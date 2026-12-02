use super::cargo_config_edit::{cargo_config_edit_reaches_a_lane, names_alias};
use super::{CARGO_CONFIG_PATH, paths_that_can_change_tests};

const BASE_CONFIG: &str = "# How to run things.\n\
    [alias]\n\
    # Runs the lane.\n\
    test-integration = \"test -p engine --tests\"\n\
    nextest-archive-integration = \"xtask lane-cargo test-integration\"\n\
    test-one-journey = \"test -p engine --test one_journey\"\n\
    \n\
    [build]\n\
    warnings = \"deny\"\n";

fn lane_texts() -> Vec<String> {
    vec![
        "run: xtask selected-cargo --selection all nextest-archive-integration\n".to_owned(),
        "pub(crate) const LANE_PACKAGES_ALIAS: &str = \"test-integration\";\n".to_owned(),
    ]
}

fn edit_reaches_a_lane(head_config: &str) -> bool {
    cargo_config_edit_reaches_a_lane(BASE_CONFIG, head_config, &lane_texts())
}

#[test]
fn should_not_reach_a_lane_when_only_comments_and_blank_lines_change() {
    let head_config = BASE_CONFIG.replace("# Runs the lane.", "# Runs the whole lane.\n\n# Twice.");
    assert!(!edit_reaches_a_lane(&head_config));
}

#[test]
fn should_not_reach_a_lane_when_nothing_changes() {
    assert!(!edit_reaches_a_lane(BASE_CONFIG));
}

#[test]
fn should_not_reach_a_lane_when_an_alias_nothing_runs_is_added_changed_or_removed() {
    let with_new_alias = BASE_CONFIG.replace(
        "\n[build]",
        "test-tiled-experts = \"test -p qwen35 --test tiled\"\n\n[build]",
    );
    let with_changed_alias = BASE_CONFIG.replace("one_journey", "another_journey");
    let without_alias = BASE_CONFIG.replace(
        "test-one-journey = \"test -p engine --test one_journey\"\n",
        "",
    );
    assert!(!edit_reaches_a_lane(&with_new_alias));
    assert!(!edit_reaches_a_lane(&with_changed_alias));
    assert!(!edit_reaches_a_lane(&without_alias));
}

#[test]
fn should_reach_a_lane_when_a_build_setting_changes() {
    assert!(edit_reaches_a_lane(&BASE_CONFIG.replace("deny", "allow")));
    assert!(edit_reaches_a_lane(&format!(
        "{BASE_CONFIG}[env]\nKEY = \"1\"\n"
    )));
}

#[test]
fn should_reach_a_lane_when_an_alias_a_workflow_runs_changes() {
    let head_config = BASE_CONFIG.replace("lane-cargo test-integration", "lane-cargo other");
    assert!(edit_reaches_a_lane(&head_config));
}

#[test]
fn should_reach_a_lane_when_an_alias_another_alias_runs_changes() {
    let base_config = BASE_CONFIG.replace("test-integration\";", "unnamed\";");
    let head_config = base_config.replace("--tests", "--lib");
    assert!(cargo_config_edit_reaches_a_lane(
        &base_config,
        &head_config,
        &[]
    ));
}

#[test]
fn should_reach_a_lane_when_an_alias_xtask_resolves_by_name_is_removed() {
    let head_config = BASE_CONFIG.replace("test-integration = \"test -p engine --tests\"\n", "");
    let xtask_source_only = vec![lane_texts().remove(1)];
    let base_config = BASE_CONFIG.replace("lane-cargo test-integration", "lane-cargo other");
    let head_config = head_config.replace("lane-cargo test-integration", "lane-cargo other");
    assert!(cargo_config_edit_reaches_a_lane(
        &base_config,
        &head_config,
        &xtask_source_only
    ));
}

#[test]
fn should_reach_a_lane_when_the_alias_table_cannot_be_read_as_names_and_values() {
    let head_config = BASE_CONFIG.replace(
        "test-one-journey = \"test -p engine --test one_journey\"",
        "test-one-journey = [\n\"test\",\n]",
    );
    assert!(edit_reaches_a_lane(&head_config));
}

#[test]
fn should_name_an_alias_only_as_a_whole_word() {
    assert!(names_alias("cargo test-unit --locked", "test-unit"));
    assert!(names_alias("test-unit", "test-unit"));
    assert!(names_alias("\"test-unit\"", "test-unit"));
    assert!(names_alias(
        "test-unit-journeys then test-unit",
        "test-unit"
    ));
    assert!(!names_alias("cargo test-unit-journeys", "test-unit"));
    assert!(!names_alias("cargo fast-test-unit", "test-unit"));
    assert!(!names_alias("cargo test_unit", "test-unit"));
    assert!(!names_alias("", "test-unit"));
    assert!(names_alias("anything", ""));
}

fn changed_paths_with_config() -> Vec<String> {
    vec![
        CARGO_CONFIG_PATH.to_owned(),
        "crates/engine/src/lib.rs".to_owned(),
    ]
}

#[test]
fn should_drop_the_config_from_selection_when_only_its_comments_changed() {
    let repository_root = crate::workspace_root_from_manifest_directory();
    let head_config_text = std::fs::read_to_string(repository_root.join(CARGO_CONFIG_PATH))
        .expect("the cargo configuration should be readable");
    let base_config_text = format!("# An explanation the change removed.\n{head_config_text}");
    assert_eq!(
        paths_that_can_change_tests(
            &repository_root,
            &changed_paths_with_config(),
            Some(base_config_text),
            Some(head_config_text),
        ),
        vec!["crates/engine/src/lib.rs".to_owned()]
    );
}

#[test]
fn should_keep_the_config_in_selection_when_a_build_setting_changed() {
    let repository_root = crate::workspace_root_from_manifest_directory();
    let head_config_text = std::fs::read_to_string(repository_root.join(CARGO_CONFIG_PATH))
        .expect("the cargo configuration should be readable");
    let base_config_text = format!("{head_config_text}\n[env]\nREMOVED_SETTING = \"1\"\n");
    assert_eq!(
        paths_that_can_change_tests(
            &repository_root,
            &changed_paths_with_config(),
            Some(base_config_text),
            Some(head_config_text),
        ),
        changed_paths_with_config()
    );
}

#[test]
fn should_keep_every_path_when_a_config_text_is_missing_or_the_config_did_not_change() {
    let repository_root = crate::workspace_root_from_manifest_directory();
    let other_paths = vec!["crates/engine/src/lib.rs".to_owned()];
    assert_eq!(
        paths_that_can_change_tests(
            &repository_root,
            &changed_paths_with_config(),
            None,
            Some(String::new()),
        ),
        changed_paths_with_config()
    );
    assert_eq!(
        paths_that_can_change_tests(
            &repository_root,
            &changed_paths_with_config(),
            Some(String::new()),
            None,
        ),
        changed_paths_with_config()
    );
    assert_eq!(
        paths_that_can_change_tests(&repository_root, &other_paths, None, None),
        other_paths
    );
}
