//! What the xtask binary's `github_actions_cache` key takes from `.cargo/config.toml`:
//! runs the `provision-xtask` action's own script against sample configurations. The
//! key must move with every build setting, or CI runs a binary built under other
//! settings, and must stay put for aliases and comments, or xtask is rebuilt in most
//! pull request runs for no change to the binary.

use crate::contract_support;

use crate::contract_support::{
    composite_action_steps, provision_xtask_action_contract, required_field, required_text,
};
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
    let build_settings_step = step_with_id(&action, BUILD_SETTINGS_STEP_ID);
    required_text(build_settings_step, "run", "the build settings step").to_owned()
}

fn step_with_id<'action>(action: &'action Value, step_id: &str) -> &'action Value {
    for action_step in composite_action_steps(action) {
        if action_step.get("id").and_then(Value::as_str) == Some(step_id) {
            return action_step;
        }
    }
    panic!("the action has no step with id {step_id}");
}

fn step_with_name<'action>(action: &'action Value, step_name: &str) -> &'action Value {
    for action_step in composite_action_steps(action) {
        if action_step.get("name").and_then(Value::as_str) == Some(step_name) {
            return action_step;
        }
    }
    panic!("the action has no step named {step_name}");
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

/// A rebuild compiles through a store of xtask's dependency objects. The
/// tool and the store are fetched only when neither the run-scoped artifact
/// nor the github_actions_cache provided the binary, so a run that reuses it
/// pays nothing for them.
#[test]
fn should_fetch_the_compiler_cache_only_when_the_binary_was_not_restored() {
    let action = provision_xtask_action_contract();
    let artifact_step = step_with_name(&action, "Download prebuilt xtask binary from this run");
    assert_eq!(
        required_text(artifact_step, "if", "artifact download"),
        "${{ inputs.prebuilt-artifact-name != '' }}"
    );
    assert!(
        required_text(artifact_step, "uses", "artifact download")
            .starts_with("actions/download-artifact@")
    );
    let artifact_inputs = required_field(artifact_step, "with", "artifact download");
    assert!(
        required_text(artifact_inputs, "path", "artifact download")
            .starts_with("${{ runner.temp }}/"),
        "download-artifact does not expand `~`, so it must target runner.temp"
    );
    assert_eq!(
        required_text(
            step_with_name(&action, "Restore xtask binary"),
            "if",
            "Restore xtask binary"
        ),
        "${{ steps.xtask-binary-artifact.outcome != 'success' }}",
        "Restore xtask binary must skip when the run-scoped artifact succeeded"
    );
    for rebuild_only_step in [
        "Provision pinned sccache for the rebuild",
        "Restore xtask dependency objects",
    ] {
        assert_eq!(
            required_text(
                step_with_name(&action, rebuild_only_step),
                "if",
                rebuild_only_step
            ),
            "${{ steps.xtask-binary-artifact.outcome != 'success' && steps.xtask-binary-cache.outputs.cache-hit != 'true' }}",
            "{rebuild_only_step} must not run when the binary was restored"
        );
    }
}

/// An sccache release can change its storage format; the store's key rotates
/// on the tool-pin manifest, so the installed release must be the pinned one.
#[test]
fn should_install_the_sccache_release_the_tool_pins_name() {
    let tool_pins_text = std::fs::read_to_string(
        contract_support::repository_root().join("third-party/tool-pins/Cargo.toml"),
    )
    .expect("the tool-pin manifest should be readable");
    let mut pinned_version = None;
    for manifest_line in tool_pins_text.lines() {
        if let Some(after_name) = manifest_line.strip_prefix("sccache = { version = \"=") {
            pinned_version = after_name.split('"').next();
        }
    }
    let pinned_version = pinned_version.expect("the tool pins name an exact sccache version");
    let action = provision_xtask_action_contract();
    let provision_step = step_with_name(&action, "Provision pinned sccache for the rebuild");
    let provision_inputs = required_field(provision_step, "with", "the sccache step");
    assert_eq!(
        required_text(provision_inputs, "tool", "the sccache step inputs"),
        format!("sccache@{pinned_version}")
    );
    assert_eq!(
        required_text(provision_inputs, "fallback", "the sccache step inputs"),
        "none",
        "a missing release must fail instead of compiling an unverified tool"
    );
}

/// A pull request's objects come from unreviewed sources, and its store would
/// only duplicate the default branch's inside the repository's budget.
#[test]
fn should_save_the_dependency_objects_only_from_the_default_branch_under_the_restored_key() {
    let action = provision_xtask_action_contract();
    let restore_step = step_with_name(&action, "Restore xtask dependency objects");
    let save_step = step_with_name(&action, "Save xtask dependency objects");
    let save_condition = required_text(save_step, "if", "the dependency save step");
    assert!(save_condition.contains("github.ref_name == github.event.repository.default_branch"));
    assert!(save_condition.contains("was_built == 'true'"));
    let restore_inputs = required_field(restore_step, "with", "the dependency restore step");
    let save_inputs = required_field(save_step, "with", "the dependency save step");
    assert_eq!(
        required_text(restore_inputs, "key", "the dependency restore inputs"),
        required_text(save_inputs, "key", "the dependency save inputs")
    );
    let store_key = required_text(save_inputs, "key", "the dependency save inputs");
    assert!(
        store_key.starts_with("astronomical-v2-xtask-sccache-")
            && store_key.contains("'third-party/tool-pins/Cargo.toml'"),
        "the store is its own family and rotates with the sccache pin"
    );
}

#[test]
fn should_compute_distinct_scoped_input_digests_for_each_modular_binary() {
    let action = provision_xtask_action_contract();
    let inputs_step = step_with_id(&action, "binary-inputs");
    let script = required_text(inputs_step, "run", "binary-inputs step");
    let repository_root = contract_support::repository_root();
    let sandbox = tempfile::tempdir().expect("sandbox tempdir");
    let script_path = sandbox.path().join("binary_inputs.sh");
    std::fs::write(&script_path, script).expect("script writes");

    let run_for_binary = |binary_name: &str| -> String {
        let outputs_file = sandbox.path().join(format!("outputs-{binary_name}"));
        std::fs::write(&outputs_file, "").expect("outputs writes");
        let status = Command::new("bash")
            .args(["--noprofile", "--norc", "-e", "-o", "pipefail"])
            .arg(&script_path)
            .current_dir(&repository_root)
            .env_remove("BASH_ENV")
            .env("TARGET_BINARY", binary_name)
            .env("GITHUB_OUTPUT", &outputs_file)
            .status()
            .expect("bash should start");
        assert!(status.success(), "binary-inputs failed for {binary_name}");
        let raw = std::fs::read_to_string(&outputs_file).expect("outputs read");
        let digest = raw
            .trim()
            .strip_prefix("scoped_inputs_id=")
            .expect("scoped_inputs_id output")
            .to_owned();
        assert_eq!(digest.len(), 64, "digest must be 64-char SHA-256");
        digest
    };

    let ci_digest = run_for_binary("xtask-ci");
    let checks_digest = run_for_binary("xtask-checks");
    let app_digest = run_for_binary("xtask-app");
    assert_ne!(ci_digest, checks_digest);
    assert_ne!(ci_digest, app_digest);
    assert_ne!(checks_digest, app_digest);
    assert_eq!(ci_digest, run_for_binary("xtask-ci"));
}
