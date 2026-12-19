//! Shared accessors for the workflow structural contract tests: typed
//! navigation over the parsed `ci.yml`, the nightly
//! `notices-freshness.yml` and `macos-packaging.yml` lanes, the OpenCode plugin's
//! npm publish workflow, and composite-action YAML so each
//! contract test reads as the assertion it pins. Each contract binary uses a
//! subset of this module, so unused members are expected per binary.
#![allow(dead_code)]

pub(crate) mod package_manifests;

use serde_yaml::Value;
use std::path::{Path, PathBuf};

/// The lane of checks that each follow one part of the repository: it fails
/// closed when the classification fails, and otherwise starts only when the
/// change touches a part one of its checks covers.
pub(crate) const EXPECTED_CHANGED_PART_AUTHORITY: &str = "${{ always() && (needs.detect-changes.result != 'success' || needs.detect-changes.outputs.changed_part_checks_required == 'true') }}";
/// The macOS build: like the other macOS lanes it fails closed when the
/// classification fails, and otherwise runs when test impact selection left
/// any package for it to test.
pub(crate) const EXPECTED_RUST_CORE_AUTHORITY: &str = "${{ always() && (needs.detect-changes.result != 'success' || needs.detect-changes.outputs.rust_core_required == 'true') }}";
pub(crate) const EXPECTED_SWIFT_NODE_AUTHORITY: &str = "${{ always() && (needs.detect-changes.result != 'success' || needs.detect-changes.outputs.swift_node_required == 'true') }}";
pub(crate) const EXPECTED_MACOS_CONCURRENCY_GROUP: &str = "macos-integration-${{ github.event_name }}-${{ github.event_name == 'pull_request' && github.ref || github.run_id }}";
pub(crate) const EXPECTED_SWIFT_CONCURRENCY_GROUP: &str = "macos-swift-node-${{ github.event_name }}-${{ github.event_name == 'pull_request' && github.ref || github.run_id }}";
/// The Observatory step names its test files by pattern, so a new test file
/// runs without anyone remembering to list it.
pub(crate) const EXPECTED_OBSERVATORY_COMMAND: &str =
    "node --test --test-reporter=spec apps/daemon/console/*.test.js";

/// The one runner image every macOS job uses. Xcode 27, the major version
/// that builds releases, ships only on this image; a job left on another
/// label would compile with a different Xcode, so its results would say
/// nothing about the app that ships and its `github_actions_cache` entries would never be shared.
pub(crate) const MACOS_RUNNER_LABEL: &str = "xcode-27";

pub(crate) fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .canonicalize()
        .expect("the workspace root should resolve above the xtask package")
}

fn parse_yaml_file(file_path: &Path) -> Value {
    let yaml_text = std::fs::read_to_string(file_path)
        .unwrap_or_else(|error| panic!("{} must be readable: {error}", file_path.display()));
    serde_yaml::from_str(&yaml_text)
        .unwrap_or_else(|error| panic!("{} must parse as YAML: {error}", file_path.display()))
}

pub(crate) fn workflow_contract() -> Value {
    parse_yaml_file(&repository_root().join(".github/workflows/ci.yml"))
}

pub(crate) fn notices_freshness_workflow_contract() -> Value {
    parse_yaml_file(&repository_root().join(".github/workflows/notices-freshness.yml"))
}

pub(crate) fn macos_packaging_workflow_contract() -> Value {
    parse_yaml_file(&repository_root().join(".github/workflows/macos-packaging.yml"))
}

pub(crate) fn opencode_plugin_publish_workflow_contract() -> Value {
    parse_yaml_file(&repository_root().join(".github/workflows/publish-opencode-plugin.yml"))
}

/// The Discord release announcement workflow, dispatched at the end of a
/// release once the live appcast and download links are verified.
pub(crate) fn discord_release_workflow_contract() -> Value {
    parse_yaml_file(&repository_root().join(".github/workflows/discord-release.yml"))
}

/// The nightly Linux workspace workflow, which pull requests do not run.
pub(crate) fn linux_workspace_workflow_contract() -> Value {
    parse_yaml_file(&repository_root().join(".github/workflows/linux-mlx.yml"))
}

/// The nightly build of the daemon on its own features.
pub(crate) fn standalone_daemon_workflow_contract() -> Value {
    parse_yaml_file(&repository_root().join(".github/workflows/standalone-daemon-build.yml"))
}

/// Every workflow in the repository, by file name, for contracts that must
/// hold across all of them rather than in one named workflow.
pub(crate) fn every_workflow_contract() -> Vec<(String, Value)> {
    let workflows_directory = repository_root().join(".github/workflows");
    let directory_entries =
        std::fs::read_dir(&workflows_directory).expect("the workflows directory must be listable");
    let mut workflow_paths = Vec::new();
    for directory_entry in directory_entries {
        let workflow_path = directory_entry
            .expect("a workflow directory entry must be readable")
            .path();
        if workflow_path.extension() == Some(std::ffi::OsStr::new("yml")) {
            workflow_paths.push(workflow_path);
        }
    }
    // Directory order is not stable, and a failure should name the same
    // workflow first on every run.
    workflow_paths.sort();
    let mut workflow_contracts = Vec::new();
    for workflow_path in workflow_paths {
        let workflow_file_name = workflow_path
            .file_name()
            .expect("a workflow file has a name")
            .to_string_lossy()
            .into_owned();
        workflow_contracts.push((workflow_file_name, parse_yaml_file(&workflow_path)));
    }
    workflow_contracts
}

pub(crate) fn composite_action_contract() -> Value {
    parse_yaml_file(&repository_root().join(".github/actions/astronomical-cache/action.yml"))
}

pub(crate) fn provision_xtask_action_contract() -> Value {
    parse_yaml_file(&repository_root().join(".github/actions/provision-xtask/action.yml"))
}

/// The steps of a composite action, in order.
pub(crate) fn composite_action_steps(action: &Value) -> Vec<&Value> {
    required_field(
        required_field(action, "runs", "the action"),
        "steps",
        "the action runs",
    )
    .as_sequence()
    .expect("the action steps must be a sequence")
    .iter()
    .collect()
}

pub(crate) fn pinned_xcode_action_contract() -> Value {
    parse_yaml_file(&repository_root().join(".github/actions/assert-pinned-xcode/action.yml"))
}

/// `on:` parses as a boolean key under YAML 1.1 schemas and as the string
/// "on" under YAML 1.2; accept either so the contract survives a parser swap.
pub(crate) fn triggers_of(workflow: &Value) -> &Value {
    let workflow_mapping = workflow
        .as_mapping()
        .expect("the workflow must be a mapping");
    workflow_mapping
        .iter()
        .find(|(key, _)| key.as_str() == Some("on") || **key == Value::Bool(true))
        .map(|(_, value)| value)
        .expect("the workflow triggers are missing")
}

pub(crate) fn required_field<'a>(value: &'a Value, field_name: &str, context: &str) -> &'a Value {
    value
        .get(field_name)
        .unwrap_or_else(|| panic!("{context} is missing {field_name}"))
}

pub(crate) fn required_text<'a>(value: &'a Value, field_name: &str, context: &str) -> &'a str {
    required_field(value, field_name, context)
        .as_str()
        .unwrap_or_else(|| panic!("{context} field {field_name} must be a string"))
}

pub(crate) fn required_bool(value: &Value, field_name: &str, context: &str) -> bool {
    required_field(value, field_name, context)
        .as_bool()
        .unwrap_or_else(|| panic!("{context} field {field_name} must be a boolean"))
}

pub(crate) fn required_u64(value: &Value, field_name: &str, context: &str) -> u64 {
    required_field(value, field_name, context)
        .as_u64()
        .unwrap_or_else(|| panic!("{context} field {field_name} must be an unsigned integer"))
}

pub(crate) fn required_job<'a>(workflow: &'a Value, job_id: &str) -> &'a Value {
    required_field(
        required_field(workflow, "jobs", "the workflow"),
        job_id,
        "the workflow jobs",
    )
}

pub(crate) fn steps_of<'a>(job: &'a Value, job_id: &str) -> Vec<&'a Value> {
    let step_sequence = required_field(job, "steps", &format!("job {job_id}"))
        .as_sequence()
        .unwrap_or_else(|| panic!("job {job_id} steps must be a sequence"));
    step_sequence.iter().collect()
}

pub(crate) fn find_step_by_id<'a>(job_steps: &[&'a Value], step_id: &str) -> &'a Value {
    job_steps
        .iter()
        .find(|step| step.get("id").and_then(Value::as_str) == Some(step_id))
        .unwrap_or_else(|| panic!("step id={step_id} is missing"))
}

pub(crate) fn find_step_by_name<'a>(job_steps: &[&'a Value], step_name: &str) -> &'a Value {
    job_steps
        .iter()
        .find(|step| step.get("name").and_then(Value::as_str) == Some(step_name))
        .unwrap_or_else(|| panic!("step name={step_name} is missing"))
}

pub(crate) fn run_text_of<'a>(step: &'a Value, step_id: &str) -> &'a str {
    required_text(step, "run", &format!("step id={step_id}"))
}

/// `actions/cache/restore@<40-hex>` shape without a regex dependency.
pub(crate) fn is_pinned_action_reference(uses_text: &str, action_name: &str) -> bool {
    let Some(after_action) = uses_text.strip_prefix(action_name) else {
        return false;
    };
    let Some(pinned_digest) = after_action.strip_prefix('@') else {
        return false;
    };
    lowercase_hex::is_lowercase_hex_of_length(pinned_digest, 40)
}

pub(crate) fn path_lines(path_text: &str) -> Vec<&str> {
    path_text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect()
}
