//! What the xtask binary's `github_actions_cache` key takes from `.cargo/config.toml`:
//! runs the `provision-xtask` action's own script against sample configurations. The
//! key must move with every build setting, or CI runs a binary built under other
//! settings, and must stay put for aliases and comments, or xtask is rebuilt in most
//! pull request runs for no change to the binary.

mod contract_support;

use contract_support::{provision_xtask_action_contract, required_field, required_text};
use serde_yaml::Value;
use std::process::Command;

const BUILD_SETTINGS_STEP_ID: &str = "cargo-build-settings";

const BASELINE_CONFIGURATION: &str = "# How to run things.\n\
    [alias]\n\
    # Runs the tooling.\n\
    xtask = \"run -p xtask --\"\n\
    \n\
    [build]\n\
    warnings = \"deny\"\n";

fn build_settings_script() -> String {
    let action = provision_xtask_action_contract();
    let action_steps = required_field(
        required_field(&action, "runs", "the action"),
        "steps",
        "the action runs",
    )
    .as_sequence()
    .expect("the action steps must be a sequence");
    for action_step in action_steps {
        if action_step.get("id").and_then(Value::as_str) == Some(BUILD_SETTINGS_STEP_ID) {
            return required_text(action_step, "run", "the build settings step").to_owned();
        }
    }
    panic!("the action has no step with id {BUILD_SETTINGS_STEP_ID}");
}

/// Runs the step under the shell GitHub uses for `shell: bash` and returns the id it
/// wrote, or `None` when the step failed.
fn build_settings_id_of(configuration_text: Option<&str>) -> Option<String> {
    let checkout = tempfile::tempdir().expect("the sandbox should exist");
    if let Some(configuration_text) = configuration_text {
        std::fs::create_dir_all(checkout.path().join(".cargo")).expect("the folder should exist");
        std::fs::write(
            checkout.path().join(".cargo/config.toml"),
            configuration_text,
        )
        .expect("the configuration writes");
    }
    let step_script = checkout.path().join("step.sh");
    std::fs::write(&step_script, build_settings_script()).expect("the step script writes");
    let outputs_file = checkout.path().join("outputs");
    std::fs::write(&outputs_file, "").expect("the outputs file writes");
    let step_status = Command::new("bash")
        .args(["--noprofile", "--norc", "-e", "-o", "pipefail"])
        .arg(&step_script)
        .current_dir(checkout.path())
        .env_remove("BASH_ENV")
        .env("GITHUB_OUTPUT", &outputs_file)
        .status()
        .expect("bash should start");
    if !step_status.success() {
        return None;
    }
    let step_outputs = std::fs::read_to_string(&outputs_file).expect("the outputs read");
    let build_settings_id = step_outputs
        .trim()
        .strip_prefix("build_settings_id=")
        .expect("the step writes one build_settings_id output");
    assert_eq!(build_settings_id.len(), 40, "the id is one git object id");
    Some(build_settings_id.to_owned())
}

#[test]
fn should_keep_the_id_when_only_aliases_and_comments_change() {
    let baseline_id = build_settings_id_of(Some(BASELINE_CONFIGURATION));
    let with_more_aliases_and_comments = "# How to run things, reworded.\n\
        \n\
        [alias]\n\
        xtask = \"run -p xtask --\"\n\
        # A new command and its explanation.\n\
        measure-speed = [\n\
        \x20   \"run\",\n\
        \x20   \"-p\",\n\
        \x20   \"xtask\",\n\
        ]\n\
        [build]\n\
        \x20 # Why warnings fail the build.\n\
        warnings = \"deny\"\n";
    assert!(baseline_id.is_some());
    assert_eq!(
        build_settings_id_of(Some(with_more_aliases_and_comments)),
        baseline_id
    );
}

#[test]
fn should_change_the_id_when_a_build_setting_changes() {
    let with_another_setting = BASELINE_CONFIGURATION.replace("\"deny\"", "\"warn\"");
    assert_ne!(
        build_settings_id_of(Some(&with_another_setting)),
        build_settings_id_of(Some(BASELINE_CONFIGURATION))
    );
}

#[test]
fn should_change_the_id_when_a_table_is_added_before_or_after_the_aliases() {
    let baseline_id = build_settings_id_of(Some(BASELINE_CONFIGURATION));
    let with_a_table_after =
        format!("{BASELINE_CONFIGURATION}[env]\nASTRONOMICAL_EXAMPLE = \"1\"\n");
    let with_a_table_before =
        format!("[target.aarch64-apple-darwin]\nlinker = \"cc\"\n{BASELINE_CONFIGURATION}");
    assert_ne!(build_settings_id_of(Some(&with_a_table_after)), baseline_id);
    assert_ne!(
        build_settings_id_of(Some(&with_a_table_before)),
        baseline_id
    );
}

#[test]
fn should_count_a_table_whose_name_only_starts_like_the_aliases() {
    let baseline_id = build_settings_id_of(Some(BASELINE_CONFIGURATION));
    let with_a_lookalike_table = format!("{BASELINE_CONFIGURATION}[alias-like]\nsetting = \"1\"\n");
    assert_ne!(
        build_settings_id_of(Some(&with_a_lookalike_table)),
        baseline_id
    );
}

#[test]
fn should_fail_the_step_when_the_configuration_is_missing() {
    assert_eq!(build_settings_id_of(None), None);
}
