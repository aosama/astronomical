//! Assertion groups for the required jobs of `ci.yml`, split out of the
//! workflow structural contract so each contract test reads as a short list
//! of the facts it pins and the contract file stays within the source-size
//! limit.

use crate::contract_support::{
    EXPECTED_CHANGED_PART_AUTHORITY, EXPECTED_MACOS_CONCURRENCY_GROUP,
    EXPECTED_RUST_CORE_AUTHORITY, EXPECTED_SWIFT_CONCURRENCY_GROUP, EXPECTED_SWIFT_NODE_AUTHORITY,
    required_bool, required_field, required_job, required_text, required_u64, steps_of,
};
use serde_yaml::Value;

pub(crate) fn assert_macos_jobs_keep_hard_caps_and_fail_closed_authority(workflow: &Value) {
    for (macos_job_id, hard_cap_minutes, expected_authority) in [
        ("rust-core", 15, EXPECTED_RUST_CORE_AUTHORITY),
        ("swift-node", 12, EXPECTED_SWIFT_NODE_AUTHORITY),
        ("neural-engine", 10, EXPECTED_CHANGED_PART_AUTHORITY),
    ] {
        let job_context = format!("job {macos_job_id}");
        let macos_job = required_job(workflow, macos_job_id);
        assert_eq!(
            required_u64(macos_job, "timeout-minutes", &job_context),
            hard_cap_minutes,
            "{macos_job_id} exceeded its hard cap"
        );
        assert_eq!(
            required_text(macos_job, "if", &job_context),
            expected_authority,
            "{macos_job_id} authority does not fail closed"
        );
    }
}

pub(crate) fn assert_macos_concurrency_never_cancels_in_flight_runs(workflow: &Value) {
    let verification_job = required_job(workflow, "rust-core");
    let swift_node_job = required_job(workflow, "swift-node");
    let verification_concurrency = required_field(verification_job, "concurrency", "job rust-core");
    assert_eq!(
        required_text(verification_concurrency, "group", "rust-core concurrency"),
        EXPECTED_MACOS_CONCURRENCY_GROUP,
        "macOS concurrency is not one group a pull request and one a run elsewhere"
    );
    assert!(
        !required_bool(
            verification_concurrency,
            "cancel-in-progress",
            "rust-core concurrency"
        ),
        "required macOS verification must not cancel in-flight runs"
    );
    let swift_concurrency = required_field(swift_node_job, "concurrency", "job swift-node");
    assert_eq!(
        required_text(swift_concurrency, "group", "swift-node concurrency"),
        EXPECTED_SWIFT_CONCURRENCY_GROUP,
        "swift-node concurrency is not one group a pull request and one a run elsewhere"
    );
    assert!(
        !required_bool(
            swift_concurrency,
            "cancel-in-progress",
            "swift-node concurrency"
        ),
        "swift-node must not cancel in-flight runs"
    );
}

pub(crate) fn assert_neural_engine_and_config_contract_lanes_are_gated(workflow: &Value) {
    let neural_engine_job = required_job(workflow, "neural-engine");
    assert_eq!(
        required_text(neural_engine_job, "name", "job neural-engine"),
        "Neural Engine, kernel and tooling checks",
        "the neural-engine lane name changed"
    );
    let config_contracts_job = required_job(workflow, "config-contracts");
    assert_eq!(
        required_text(config_contracts_job, "name", "job config-contracts"),
        "Formatting and configuration contracts",
        "the config-contracts lane name changed"
    );
    assert_eq!(
        required_u64(
            config_contracts_job,
            "timeout-minutes",
            "job config-contracts"
        ),
        8,
        "config-contracts exceeded its hard cap"
    );
    assert!(
        required_text(config_contracts_job, "if", "job config-contracts")
            .contains("needs.detect-changes.result =="),
        "config contracts must require successful classification"
    );
    // The formatting check has no job of its own, so it must stay a step here.
    let mut checks_formatting = false;
    for contracts_step in config_contracts_job
        .get("steps")
        .and_then(Value::as_sequence)
        .expect("the config-contracts job has steps")
    {
        if let Some(step_text) = contracts_step.get("run").and_then(Value::as_str) {
            checks_formatting |= step_text.contains("cargo fmt --all -- --check");
        }
    }
    assert!(checks_formatting, "no lane checks Rust formatting any more");
}

pub(crate) fn assert_linux_pr_guard_and_neural_engine_mlx_link_check(workflow: &Value) {
    let guard_job = required_job(workflow, "linux-pr-guard");
    assert_eq!(
        required_text(guard_job, "name", "job linux-pr-guard"),
        "Linux PR guard"
    );
    assert_eq!(
        required_text(guard_job, "runs-on", "job linux-pr-guard"),
        "ubuntu-24.04"
    );
    assert!(
        required_u64(guard_job, "timeout-minutes", "job linux-pr-guard") <= 20,
        "linux-pr-guard exceeded its 20-minute cap"
    );
    let guard_condition = required_text(guard_job, "if", "job linux-pr-guard");
    assert!(guard_condition.contains("needs.detect-changes.result != 'success'"));
    assert!(guard_condition.contains("needs.detect-changes.outputs.rust_core_required == 'true'"));
    assert!(
        guard_condition
            .contains("needs.detect-changes.outputs.neural_engine_tests_required == 'true'")
    );
    let guard_steps = steps_of(guard_job, "linux-pr-guard");
    let guard_runs = guard_steps
        .iter()
        .filter_map(|step| step.get("run").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(guard_runs.contains("cargo check --locked --workspace --all-targets"));
    assert!(guard_runs.contains("cargo build --locked --workspace --all-targets"));
    assert!(guard_runs.contains("cargo nextest run --locked --workspace --no-fail-fast"));
    for step in &guard_steps {
        if let Some(with_map) = step.get("with").and_then(Value::as_mapping) {
            assert_ne!(
                with_map
                    .get(Value::from("operation"))
                    .and_then(Value::as_str),
                Some("save"),
                "linux-pr-guard must restore caches read-only; nightly linux-mlx owns Linux cache saves"
            );
        }
    }

    let neural_engine_runs = steps_of(required_job(workflow, "neural-engine"), "neural-engine")
        .iter()
        .filter_map(|step| step.get("run").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        neural_engine_runs
            .contains("cargo test --locked --no-run -p neural-engine --features mlx-hand-off"),
        "neural-engine lane must verify mlx-hand-off test linking on macOS PRs"
    );
}
