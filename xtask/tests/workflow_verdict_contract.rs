//! The verdict fan-in contract, as typed Rust: parses
//! `.github/workflows/ci.yml` and pins the one required check that decides
//! the merge gate from every lane's terminal result (issue #1553), then
//! executes the workflow's real verdict script under every lane-outcome
//! scenario so the decision logic is proven, not merely quoted. The general
//! workflow structure lives in the companion `workflow_structural_contract`
//! test binary; the per-tier lane split in `workflow_lane_split_contract`.

mod contract_support;
mod workflow_verdict_scenarios;

use contract_support::{
    find_step_by_name, required_field, required_job, required_text, required_u64, run_text_of,
    steps_of, workflow_contract,
};
use workflow_verdict_scenarios::assert_verdict_script_decides_every_scenario;

/// The lanes the verdict must fan in, in workflow order: the classifier, the
/// macOS build job, the unit and integration test lanes the
/// macOS build feeds, the Neural Engine crate lane, the second macOS contract
/// job, and the three ubuntu lanes. A lane removed from this list escapes the
/// merge gate entirely.
const EXPECTED_VERDICT_LANES: [&str; 11] = [
    "detect-changes",
    "rust-core",
    "unit-tests",
    "integration-tests",
    "neural-engine",
    "linux-pr-guard",
    "swift-node",
    "config-contracts",
    "notices-freshness",
    "catalog-check",
    "opencode-plugin",
];

#[test]
fn verdict_fan_in_fails_closed_over_every_lane() {
    let workflow = workflow_contract();
    let verdict_job = required_job(&workflow, "verdict");
    assert_eq!(
        required_text(verdict_job, "name", "job verdict"),
        "CI verdict",
        "the required verdict check name changed"
    );
    assert_eq!(
        required_text(verdict_job, "if", "job verdict"),
        "${{ always() }}",
        "the verdict must run even when a lane failed; a skipped verdict satisfies required checks and lets failures merge"
    );
    let verdict_needs = required_field(verdict_job, "needs", "job verdict");
    let needed_lanes: Vec<&str> = verdict_needs
        .as_sequence()
        .expect("verdict needs must be a sequence")
        .iter()
        .map(|lane| lane.as_str().expect("verdict needs must be strings"))
        .collect();
    assert_eq!(
        needed_lanes, EXPECTED_VERDICT_LANES,
        "the verdict must fan in every lane; a lane outside its needs list escapes the merge gate"
    );
    assert_eq!(
        required_u64(verdict_job, "timeout-minutes", "job verdict"),
        2,
        "the verdict exceeded its hard cap"
    );
    assert_eq!(
        required_text(verdict_job, "runs-on", "job verdict"),
        "ubuntu-24.04",
        "the verdict is a decision node, not a macOS workload"
    );
    let verdict_steps = steps_of(verdict_job, "verdict");
    let verdict_step = find_step_by_name(
        &verdict_steps,
        "Fail closed unless every lane is green or legitimately skipped",
    );
    let verdict_text = run_text_of(verdict_step, "verdict");
    for lane in EXPECTED_VERDICT_LANES {
        assert!(
            verdict_text.contains(&format!("needs.{lane}.result")),
            "the verdict stopped consulting {lane}"
        );
    }
    assert!(
        verdict_text.contains("needs.detect-changes.outputs.macos_verification_required"),
        "the verdict lost its classifier input"
    );
    assert!(
        verdict_text.contains("exit 1"),
        "the verdict does not fail closed"
    );
    assert_verdict_enforces_skip_legitimacy(verdict_text);
}

fn assert_verdict_enforces_skip_legitimacy(verdict_text: &str) {
    // A skip is legitimate only under the classifier's decision: every
    // macOS-gated lane (the build job, the lanes it feeds, the Neural Engine
    // and Swift lanes) may skip when macOS verification is not required; each
    // other lane must reach success on its own.
    assert!(
        verdict_text.contains("skipped while classification requires macOS verification"),
        "the verdict lost its skip-legitimacy check"
    );
    assert!(
        verdict_text.contains("needs.detect-changes.outputs.notices_inputs_changed")
            && verdict_text.contains("skipped while classification requires a notices check"),
        "the notices-freshness lane may skip without the classifier's consent"
    );
    assert!(
        verdict_text.contains("needs.detect-changes.outputs.catalog_check_required")
            && verdict_text.contains("skipped while classification requires a catalog check"),
        "the catalog-check lane may skip without the classifier's consent"
    );
    assert!(
        verdict_text.contains("needs.detect-changes.outputs.opencode_plugin_check_required")
            && verdict_text.contains("skipped while classification requires a plugin check"),
        "the opencode-plugin lane may skip without the classifier's consent"
    );
    assert!(
        verdict_text.contains("needs.detect-changes.outputs.neural_engine_tests_required")
            && verdict_text.contains("skipped while classification requires a Linux PR guard"),
        "the linux-pr-guard lane may skip without the classifier's consent"
    );
    assert!(
        verdict_text.contains("lane=config-contracts"),
        "the config-contracts lane escaped the verdict"
    );
}

const MACOS_GATED_LANES: [&str; 6] = [
    "rust-core",
    "unit-tests",
    "integration-tests",
    "neural-engine",
    "linux-pr-guard",
    "swift-node",
];

#[test]
fn verdict_script_decides_every_scenario_correctly() {
    let workflow = workflow_contract();
    let verdict_job = required_job(&workflow, "verdict");
    let verdict_steps = steps_of(verdict_job, "verdict");
    let verdict_step = find_step_by_name(
        &verdict_steps,
        "Fail closed unless every lane is green or legitimately skipped",
    );
    let verdict_template = run_text_of(verdict_step, "verdict");
    assert_verdict_script_decides_every_scenario(verdict_template);
}

/// The verdict with every lane green except what these name.
fn verdict_passes_with_swift_lane(swift_node_required: &str, swift_node_result: &str) -> bool {
    let workflow = workflow_contract();
    let verdict_steps = steps_of(required_job(&workflow, "verdict"), "verdict");
    let verdict_step = find_step_by_name(
        &verdict_steps,
        "Fail closed unless every lane is green or legitimately skipped",
    );
    let mut script = run_text_of(verdict_step, "verdict")
        .replace(
            "${{ needs.detect-changes.outputs.macos_verification_required }}",
            "true",
        )
        .replace(
            "${{ needs.detect-changes.outputs.swift_node_required }}",
            swift_node_required,
        )
        .replace("${{ needs.detect-changes.result }}", "success")
        .replace("${{ needs.config-contracts.result }}", "success")
        .replace("${{ needs.swift-node.result }}", swift_node_result);
    script = with_untouched_linux_lanes_skipped(script);
    for lane in MACOS_GATED_LANES {
        script = script.replace(&format!("${{{{ needs.{lane}.result }}}}"), "success");
    }
    let script_directory = tempfile::tempdir().expect("a temporary directory");
    let script_path = script_directory.path().join("verdict.sh");
    std::fs::write(&script_path, script).expect("the verdict script should persist");
    std::process::Command::new("bash")
        .arg(&script_path)
        .output()
        .expect("the verdict script should execute")
        .status
        .success()
}

#[test]
fn should_accept_a_skipped_swift_lane_only_when_nothing_it_reads_changed() {
    assert!(verdict_passes_with_swift_lane("false", "skipped"));
    assert!(!verdict_passes_with_swift_lane("true", "skipped"));
}

#[test]
fn should_still_fail_a_swift_lane_that_ran_and_failed_whether_or_not_it_was_required() {
    assert!(!verdict_passes_with_swift_lane("false", "failure"));
    assert!(!verdict_passes_with_swift_lane("true", "failure"));
    assert!(!verdict_passes_with_swift_lane("false", "cancelled"));
    assert!(verdict_passes_with_swift_lane("true", "success"));
}

/// Marks every Linux lane whose inputs a scenario leaves untouched as skipped
/// with the classifier's consent. A placeholder the caller already filled is
/// gone from the script, so this only fills what the caller left.
fn with_untouched_linux_lanes_skipped(script: String) -> String {
    with_full_rust_test_selection(script)
        .replace(
            "${{ needs.detect-changes.outputs.notices_inputs_changed }}",
            "false",
        )
        .replace("${{ needs.notices-freshness.result }}", "skipped")
        .replace(
            "${{ needs.detect-changes.outputs.catalog_check_required }}",
            "false",
        )
        .replace("${{ needs.catalog-check.result }}", "skipped")
        .replace(
            "${{ needs.detect-changes.outputs.opencode_plugin_check_required }}",
            "false",
        )
        .replace("${{ needs.opencode-plugin.result }}", "skipped")
}

/// Fills the test impact selection's lane flags as a full run sets them, so
/// a scenario that does not name them is decided by the older rules alone.
/// A placeholder the caller already filled is gone, so this only fills the rest.
fn with_full_rust_test_selection(script: String) -> String {
    script
        .replace(
            "${{ needs.detect-changes.outputs.rust_core_required }}",
            "true",
        )
        .replace(
            "${{ needs.detect-changes.outputs.neural_engine_tests_required }}",
            "false",
        )
        // A full run runs its tests: only a publishing-only run leaves them out.
        .replace(
            "${{ needs.detect-changes.outputs.rust_test_runs_required }}",
            "true",
        )
        // A full run also opens the lane of checks that follow one part each.
        .replace(
            "${{ needs.detect-changes.outputs.changed_part_checks_required }}",
            "true",
        )
}

/// The flags a test impact selection published for a pull request the macOS
/// lanes verify, and the result every macOS lane reported.
struct SelectionScenario {
    rust_core_required: &'static str,
    lane_results: &'static [(&'static str, &'static str)],
}

fn verdict_passes_with_selection(selection_scenario: &SelectionScenario) -> bool {
    let workflow = workflow_contract();
    let verdict_steps = steps_of(required_job(&workflow, "verdict"), "verdict");
    let verdict_step = find_step_by_name(
        &verdict_steps,
        "Fail closed unless every lane is green or legitimately skipped",
    );
    verdict_template_passes_with_selection(run_text_of(verdict_step, "verdict"), selection_scenario)
}

/// Runs `verdict_template` with the scenario's flags and results filled in;
/// a placeholder the caller already filled is left as the caller set it.
fn verdict_template_passes_with_selection(
    verdict_template: &str,
    selection_scenario: &SelectionScenario,
) -> bool {
    let mut script = verdict_template
        .replace(
            "${{ needs.detect-changes.outputs.macos_verification_required }}",
            "true",
        )
        .replace(
            "${{ needs.detect-changes.outputs.swift_node_required }}",
            "true",
        )
        .replace(
            "${{ needs.detect-changes.outputs.rust_core_required }}",
            selection_scenario.rust_core_required,
        )
        .replace("${{ needs.detect-changes.result }}", "success")
        .replace("${{ needs.config-contracts.result }}", "success");
    script = with_untouched_linux_lanes_skipped(script);
    for lane in MACOS_GATED_LANES {
        let mut lane_result = "success";
        for (named_lane, named_result) in selection_scenario.lane_results {
            if *named_lane == lane {
                lane_result = named_result;
            }
        }
        script = script.replace(&format!("${{{{ needs.{lane}.result }}}}"), lane_result);
    }
    let script_directory = tempfile::tempdir().expect("a temporary directory");
    let script_path = script_directory.path().join("verdict.sh");
    std::fs::write(&script_path, script).expect("the verdict script should persist");
    std::process::Command::new("bash")
        .arg(&script_path)
        .output()
        .expect("the verdict script should execute")
        .status
        .success()
}

/// A Swift-only pull request selects no package: the build and both Rust
/// test lanes skip, and the gate still passes on the lanes that ran.
#[test]
fn should_pass_a_pull_request_whose_selection_leaves_out_every_rust_lane() {
    assert!(verdict_passes_with_selection(&SelectionScenario {
        rust_core_required: "false",
        lane_results: &[
            ("rust-core", "skipped"),
            ("unit-tests", "skipped"),
            ("integration-tests", "skipped"),
            ("linux-pr-guard", "skipped"),
        ],
    }));
}

/// The selection may only leave out the lanes its own flag names: a skipped
/// lane it required, or a skipped lane it never mentions, still fails.
#[test]
fn should_fail_a_lane_skipped_while_the_selection_requires_it() {
    assert!(!verdict_passes_with_selection(&SelectionScenario {
        rust_core_required: "true",
        lane_results: &[("rust-core", "skipped")],
    }));
    assert!(!verdict_passes_with_selection(&SelectionScenario {
        rust_core_required: "true",
        lane_results: &[("integration-tests", "skipped")],
    }));
    assert!(!verdict_passes_with_selection(&SelectionScenario {
        rust_core_required: "false",
        lane_results: &[("neural-engine", "skipped")],
    }));
}

#[test]
fn should_fail_a_selected_lane_that_ran_and_failed() {
    assert!(!verdict_passes_with_selection(&SelectionScenario {
        rust_core_required: "true",
        lane_results: &[("unit-tests", "failure")],
    }));
    assert!(!verdict_passes_with_selection(&SelectionScenario {
        rust_core_required: "true",
        lane_results: &[("integration-tests", "failure")],
    }));
}

/// A default-branch run whose tree already passed and that only publishes:
/// the build ran, and the result each test lane reported.
fn verdict_passes_when_publishing_only(
    rust_test_runs_required: &str,
    lane_results: &'static [(&'static str, &'static str)],
) -> bool {
    let workflow = workflow_contract();
    let verdict_steps = steps_of(required_job(&workflow, "verdict"), "verdict");
    let verdict_step = find_step_by_name(
        &verdict_steps,
        "Fail closed unless every lane is green or legitimately skipped",
    );
    let flagged_template = run_text_of(verdict_step, "verdict").replace(
        "${{ needs.detect-changes.outputs.rust_test_runs_required }}",
        rust_test_runs_required,
    );
    verdict_template_passes_with_selection(
        &flagged_template,
        &SelectionScenario {
            rust_core_required: "true",
            lane_results,
        },
    )
}

#[test]
fn should_pass_a_publishing_only_run_whose_test_lanes_skipped_behind_a_green_build() {
    assert!(verdict_passes_when_publishing_only(
        "false",
        &[
            ("unit-tests", "skipped"),
            ("integration-tests", "skipped"),
            ("linux-pr-guard", "skipped"),
        ],
    ));
}

/// The flag opens nothing but the two test lanes, and only behind a build
/// that succeeded: a skipped build, a skipped lane of another kind, or a test
/// lane that ran and failed still fails the gate.
#[test]
fn should_fail_a_publishing_only_run_that_skipped_more_than_its_test_lanes() {
    assert!(!verdict_passes_when_publishing_only(
        "false",
        &[
            ("rust-core", "skipped"),
            ("unit-tests", "skipped"),
            ("integration-tests", "skipped"),
        ],
    ));
    assert!(!verdict_passes_when_publishing_only(
        "false",
        &[("neural-engine", "skipped")],
    ));
    assert!(!verdict_passes_when_publishing_only(
        "false",
        &[("unit-tests", "failure")],
    ));
}

#[test]
fn should_fail_skipped_test_lanes_when_the_classifier_did_not_say_publishing_only() {
    let skipped_test_lanes: &[(&str, &str)] =
        &[("unit-tests", "skipped"), ("integration-tests", "skipped")];
    assert!(!verdict_passes_when_publishing_only(
        "true",
        skipped_test_lanes
    ));
    assert!(!verdict_passes_when_publishing_only("", skipped_test_lanes));
}

/// One Linux lane the classifier opens on its own: the classifier output that
/// requires it and the job whose result the verdict reads.
struct LinuxLane {
    required_output: &'static str,
    job: &'static str,
}

const CATALOG_LANE: LinuxLane = LinuxLane {
    required_output: "catalog_check_required",
    job: "catalog-check",
};

const OPENCODE_PLUGIN_LANE: LinuxLane = LinuxLane {
    required_output: "opencode_plugin_check_required",
    job: "opencode-plugin",
};

/// The verdict for a run where the macOS lanes ran (or skipped when not
/// required) and one Linux lane, required or not, reported `lane_result`.
fn verdict_passes_with_linux_lane(
    linux_lane: &LinuxLane,
    macos_verification_required: &str,
    lane_required: &str,
    lane_result: &str,
) -> bool {
    let workflow = workflow_contract();
    let verdict_steps = steps_of(required_job(&workflow, "verdict"), "verdict");
    let verdict_step = find_step_by_name(
        &verdict_steps,
        "Fail closed unless every lane is green or legitimately skipped",
    );
    let macos_lane_result = if macos_verification_required == "true" {
        "success"
    } else {
        "skipped"
    };
    let mut script = run_text_of(verdict_step, "verdict")
        .replace(
            "${{ needs.detect-changes.outputs.macos_verification_required }}",
            macos_verification_required,
        )
        .replace(
            "${{ needs.detect-changes.outputs.swift_node_required }}",
            "false",
        )
        .replace("${{ needs.detect-changes.result }}", "success")
        .replace("${{ needs.config-contracts.result }}", "success")
        .replace(
            &format!(
                "${{{{ needs.detect-changes.outputs.{} }}}}",
                linux_lane.required_output
            ),
            lane_required,
        )
        .replace(
            &format!("${{{{ needs.{}.result }}}}", linux_lane.job),
            lane_result,
        );
    script = with_untouched_linux_lanes_skipped(script);
    for lane in MACOS_GATED_LANES {
        script = script.replace(
            &format!("${{{{ needs.{lane}.result }}}}"),
            macos_lane_result,
        );
    }
    let script_directory = tempfile::tempdir().expect("a temporary directory");
    let script_path = script_directory.path().join("verdict.sh");
    std::fs::write(&script_path, script).expect("the verdict script should persist");
    std::process::Command::new("bash")
        .arg(&script_path)
        .output()
        .expect("the verdict script should execute")
        .status
        .success()
}

#[test]
fn should_pass_a_catalog_only_change_on_the_catalog_lane_alone() {
    assert!(verdict_passes_with_linux_lane(
        &CATALOG_LANE,
        "false",
        "true",
        "success"
    ));
}

#[test]
fn should_fail_a_catalog_change_whose_catalog_lane_skipped_failed_or_was_cancelled() {
    assert!(!verdict_passes_with_linux_lane(
        &CATALOG_LANE,
        "false",
        "true",
        "skipped"
    ));
    assert!(!verdict_passes_with_linux_lane(
        &CATALOG_LANE,
        "false",
        "true",
        "failure"
    ));
    assert!(!verdict_passes_with_linux_lane(
        &CATALOG_LANE,
        "true",
        "true",
        "cancelled"
    ));
}

#[test]
fn should_accept_a_skipped_catalog_lane_only_when_no_catalog_input_changed() {
    assert!(verdict_passes_with_linux_lane(
        &CATALOG_LANE,
        "true",
        "false",
        "skipped"
    ));
    assert!(verdict_passes_with_linux_lane(
        &CATALOG_LANE,
        "true",
        "true",
        "success"
    ));
}

#[test]
fn should_pass_a_plugin_only_change_on_the_plugin_lane_alone() {
    assert!(verdict_passes_with_linux_lane(
        &OPENCODE_PLUGIN_LANE,
        "false",
        "true",
        "success"
    ));
}

#[test]
fn should_fail_a_plugin_change_whose_plugin_lane_skipped_failed_or_was_cancelled() {
    assert!(!verdict_passes_with_linux_lane(
        &OPENCODE_PLUGIN_LANE,
        "false",
        "true",
        "skipped"
    ));
    assert!(!verdict_passes_with_linux_lane(
        &OPENCODE_PLUGIN_LANE,
        "false",
        "true",
        "failure"
    ));
    assert!(!verdict_passes_with_linux_lane(
        &OPENCODE_PLUGIN_LANE,
        "true",
        "true",
        "cancelled"
    ));
}

#[test]
fn should_accept_a_skipped_plugin_lane_only_when_no_plugin_input_changed() {
    assert!(verdict_passes_with_linux_lane(
        &OPENCODE_PLUGIN_LANE,
        "true",
        "false",
        "skipped"
    ));
    assert!(!verdict_passes_with_linux_lane(
        &OPENCODE_PLUGIN_LANE,
        "true",
        "false",
        "failure"
    ));
}

/// The lane of checks that each follow one part of the repository does not
/// start when a change touches none of those parts, and only then may it
/// skip: the classifier's flag is the one thing that excuses it.
fn verdict_passes_with_changed_part_checks(
    changed_part_checks_required: &str,
    neural_engine_result: &str,
) -> bool {
    let workflow = workflow_contract();
    let verdict_steps = steps_of(required_job(&workflow, "verdict"), "verdict");
    let verdict_step = find_step_by_name(
        &verdict_steps,
        "Fail closed unless every lane is green or legitimately skipped",
    );
    let mut script = run_text_of(verdict_step, "verdict")
        .replace(
            "${{ needs.detect-changes.outputs.macos_verification_required }}",
            "true",
        )
        .replace(
            "${{ needs.detect-changes.outputs.swift_node_required }}",
            "true",
        )
        .replace(
            "${{ needs.detect-changes.outputs.changed_part_checks_required }}",
            changed_part_checks_required,
        )
        .replace("${{ needs.neural-engine.result }}", neural_engine_result)
        .replace("${{ needs.detect-changes.result }}", "success")
        .replace("${{ needs.config-contracts.result }}", "success");
    script = with_untouched_linux_lanes_skipped(script);
    for lane in MACOS_GATED_LANES {
        script = script.replace(&format!("${{{{ needs.{lane}.result }}}}"), "success");
    }
    let script_directory = tempfile::tempdir().expect("a temporary directory");
    let script_path = script_directory.path().join("verdict.sh");
    std::fs::write(&script_path, script).expect("the verdict script should persist");
    std::process::Command::new("bash")
        .arg(&script_path)
        .output()
        .expect("the verdict script should execute")
        .status
        .success()
}

#[test]
fn should_accept_a_skipped_part_checks_lane_only_when_no_checked_part_changed() {
    assert!(verdict_passes_with_changed_part_checks("false", "skipped"));
    assert!(verdict_passes_with_changed_part_checks("true", "success"));
    assert!(!verdict_passes_with_changed_part_checks("true", "skipped"));
    // A flag the classifier never published is not consent to skip.
    assert!(!verdict_passes_with_changed_part_checks("", "skipped"));
}

#[test]
fn should_fail_a_part_checks_lane_that_ran_and_failed_or_was_cancelled() {
    assert!(!verdict_passes_with_changed_part_checks("true", "failure"));
    assert!(!verdict_passes_with_changed_part_checks("false", "failure"));
    assert!(!verdict_passes_with_changed_part_checks(
        "true",
        "cancelled"
    ));
}
