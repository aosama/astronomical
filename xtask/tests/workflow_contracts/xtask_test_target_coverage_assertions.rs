//! Verifies that every `[[test]]` target declared in `xtask/Cargo.toml`
//! (`autotests = false`) is explicitly executed by an uncommented CI lane step.

use crate::contract_support::{
    self, find_step_by_name, required_job, run_text_of, steps_of, workflow_contract,
};

fn workflow_contract_targets(xtask_manifest_text: &str) -> Vec<&str> {
    let mut contract_targets = Vec::new();
    for manifest_line in xtask_manifest_text.lines() {
        let Some(after_name) = manifest_line.strip_prefix("name = \"") else {
            continue;
        };
        let target_name = after_name.trim_end_matches('"');
        if target_name.starts_with("workflow_") && target_name.ends_with("_contract") {
            contract_targets.push(target_name);
        }
    }
    contract_targets
}

fn contract_targets_missing_from_lane<'a>(
    contract_targets: &[&'a str],
    lane_text: &str,
) -> Vec<&'a str> {
    let mut missing_targets = Vec::new();
    for contract_target in contract_targets {
        if !lane_runs_test_target(lane_text, contract_target) {
            missing_targets.push(*contract_target);
        }
    }
    missing_targets
}

/// Line by line, so a commented-out invocation does not count as running the
/// target, and word by word, so `--test foo` never counts as `--test foo_bar`
/// while one command may name several targets.
fn lane_runs_test_target(lane_text: &str, test_target: &str) -> bool {
    for lane_line in lane_text.lines() {
        let trimmed_line = lane_line.trim();
        if !trimmed_line.starts_with('#') && line_names_test_target(trimmed_line, test_target) {
            return true;
        }
    }
    false
}

/// Whether one uncommented line passes `--test test_target`.
fn line_names_test_target(lane_line: &str, test_target: &str) -> bool {
    let line_words: Vec<&str> = lane_line.split_whitespace().collect();
    for word_pair in line_words.windows(2) {
        if word_pair[0] == "--test" && word_pair[1] == test_target {
            return true;
        }
    }
    false
}

#[test]
fn should_count_a_target_named_among_several_but_never_a_longer_one() {
    let lane_text = "cargo test --locked -p xtask --bin xtask --test first_journeys --test second_journeys\n# cargo test --test commented_journeys";
    assert!(lane_runs_test_target(lane_text, "first_journeys"));
    assert!(lane_runs_test_target(lane_text, "second_journeys"));
    assert!(
        !lane_runs_test_target(lane_text, "first"),
        "a prefix of a named target is not that target"
    );
    assert!(!lane_runs_test_target(lane_text, "commented_journeys"));
}

/// The lane names its targets one by one, so a new contract passes locally and then
/// never runs in CI. That happened to the xtask binary contract.
#[test]
fn should_run_every_workflow_contract_on_the_config_lane() {
    let xtask_manifest_text =
        std::fs::read_to_string(contract_support::repository_root().join("xtask/Cargo.toml"))
            .expect("the xtask manifest should be readable");
    let test_targets = xtask_test_targets(&xtask_manifest_text);
    assert!(test_targets.contains(&"workflow_contracts"));
    let workflow = workflow_contract();
    let lane_steps = steps_of(
        required_job(&workflow, "config-contracts"),
        "config-contracts",
    );
    let lane_step = find_step_by_name(&lane_steps, "Run workflow contracts");
    let lane_text = run_text_of(lane_step, "config-contracts");
    assert!(lane_runs_test_target(lane_text, "workflow_contracts"));

    let hub_text = std::fs::read_to_string(
        contract_support::repository_root().join("xtask/tests/workflow_contracts.rs"),
    )
    .expect("workflow_contracts.rs should be readable");
    for entry in std::fs::read_dir(
        contract_support::repository_root().join("xtask/tests/workflow_contracts"),
    )
    .expect("workflow_contracts directory should exist")
    .flatten()
    {
        let file_name = entry.file_name().to_string_lossy().into_owned();
        if file_name.starts_with("workflow_") && file_name.ends_with("_contract.rs") {
            assert!(
                hub_text.contains(&file_name),
                "workflow contract module {file_name} is not wired into xtask/tests/workflow_contracts.rs"
            );
        }
    }
}

#[test]
fn should_report_a_contract_the_lane_leaves_out() {
    let contract_targets = ["workflow_listed_contract", "workflow_forgotten_contract"];
    assert_eq!(
        contract_targets_missing_from_lane(
            &contract_targets,
            "cargo test --test workflow_listed_contract\n"
        ),
        vec!["workflow_forgotten_contract"]
    );
}

#[test]
fn should_not_count_a_commented_out_contract_as_running() {
    assert!(!lane_runs_test_target(
        "# cargo test --test workflow_listed_contract\n",
        "workflow_listed_contract"
    ));
    assert!(lane_runs_test_target(
        "  cargo test --locked -p xtask --test workflow_listed_contract",
        "workflow_listed_contract"
    ));
}

#[test]
fn should_read_only_workflow_contracts_from_the_manifest() {
    let manifest_text = "name = \"xtask\"\n\
                         name = \"integration_gh_shim_journeys\"\n\
                         name = \"workflow_listed_contract\"\n";
    assert_eq!(
        workflow_contract_targets(manifest_text),
        vec!["workflow_listed_contract"]
    );
}

/// Only `[[test]]` sections: the package and any binary also have a `name` line.
fn xtask_test_targets(xtask_manifest_text: &str) -> Vec<&str> {
    let mut test_targets = Vec::new();
    let mut is_in_test_section = false;
    for manifest_line in xtask_manifest_text.lines() {
        if manifest_line.starts_with('[') {
            is_in_test_section = manifest_line.trim() == "[[test]]";
            continue;
        }
        if !is_in_test_section {
            continue;
        }
        if let Some(after_name) = manifest_line.strip_prefix("name = \"") {
            test_targets.push(after_name.trim_end_matches('"'));
        }
    }
    test_targets
}

/// `autotests = false` means a target runs only where a lane names it, so a new one
/// passes locally and then never runs in CI. Five targets sat like that.
#[test]
fn should_run_every_xtask_test_target_in_ci() {
    let xtask_manifest_text =
        std::fs::read_to_string(contract_support::repository_root().join("xtask/Cargo.toml"))
            .expect("the xtask manifest should be readable");
    let test_targets = xtask_test_targets(&xtask_manifest_text);
    assert!(test_targets.contains(&"integration_gh_shim_journeys"));
    let workflow = workflow_contract();
    let config_steps = steps_of(
        required_job(&workflow, "config-contracts"),
        "config-contracts",
    );
    let config_step = find_step_by_name(&config_steps, "Run workflow contracts");
    let repository_contracts_step =
        find_step_by_name(&config_steps, "Run Rust repository contracts");
    let neural_engine_steps = steps_of(required_job(&workflow, "neural-engine"), "neural-engine");
    let xtask_tests_step =
        find_step_by_name(&neural_engine_steps, "Run the xtask unit and journey tests");
    let lanes_text = format!(
        "{}\n{}\n{}",
        run_text_of(config_step, "config-contracts"),
        run_text_of(repository_contracts_step, "repository-contracts"),
        run_text_of(xtask_tests_step, "xtask-unit-tests")
    );
    assert_eq!(
        contract_targets_missing_from_lane(&test_targets, &lanes_text),
        Vec::<&str>::new()
    );
}

#[test]
fn should_read_only_test_sections_from_the_manifest() {
    let manifest_text = "[package]\nname = \"xtask\"\n\n\
                         [[bin]]\nname = \"xtask\"\n\n\
                         [[test]]\nname = \"listed_journeys\"\npath = \"tests/listed.rs\"\n";
    assert_eq!(xtask_test_targets(manifest_text), vec!["listed_journeys"]);
}

#[test]
fn should_find_no_test_targets_in_a_manifest_without_test_sections() {
    let manifest_text = "[package]\nname = \"xtask\"\n";
    assert_eq!(xtask_test_targets(manifest_text), Vec::<&str>::new());
}
