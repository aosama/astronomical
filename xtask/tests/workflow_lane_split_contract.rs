//! The lane-split contract, as typed Rust: pins the build-once, run-per-tier
//! shape of `.github/workflows/ci.yml` (issue #1553 phase 2b) — the macOS
//! build job packs one nextest archive per tier, each per-tier lane checks
//! out the source and runs its filters against its own archive without
//! compiling, and cargo-nextest is provisioned through one SHA-pinned,
//! digest-verifying install action. Companion binaries: the general structure
//! (`workflow_structural_contract`) and the merge-gate fan-in
//! (`workflow_verdict_contract`).

mod archived_metallib_assertions;
mod contract_support;
mod selected_integration_step_assertions;

use archived_metallib_assertions::assert_unit_lane_reads_the_metallib_from_its_archive;
use contract_support::{
    MACOS_RUNNER_LABEL, find_step_by_name, is_pinned_action_reference, required_field,
    required_job, required_text, required_u64, run_text_of, steps_of, triggers_of,
    workflow_contract,
};
use selected_integration_step_assertions::assert_selected_integration_steps_follow_their_flags;
use serde_yaml::Value;

/// What lets a tier lane start: anything but the classifier's explicit
/// "these bytes already passed, this run only publishes".
const TEST_RUNS_GATE: &str =
    "${{ needs.detect-changes.outputs.rust_test_runs_required != 'false' }}";

/// The lanes that run the build's archives: job id, job name, and the name
/// of the step that runs the lane's first archive.
const TIER_LANES: [(&str, &str, &str); 2] = [
    (
        "unit-tests",
        "Unit tests",
        "Run Unit tests from the build archive",
    ),
    (
        "integration-tests",
        "Integration, REST and end-to-end tests",
        "Run Integration tests from the build archive",
    ),
];

#[test]
fn build_job_packs_one_archive_per_tier_lane() {
    let workflow = workflow_contract();
    let build_steps = steps_of(required_job(&workflow, "rust-core"), "rust-core");
    let archive_step = find_step_by_name(&build_steps, "Archive test binaries");
    let archive_text = run_text_of(archive_step, "archive-test-binaries");
    // Each archive alias runs through test impact selection, which narrows
    // its packages and skips an archive no selected package fills.
    for archive_alias in [
        "xtask selected-cargo --selection \"$RUST_TEST_SELECTION\" nextest-archive-unit-lib",
        "xtask selected-cargo --selection \"$RUST_TEST_SELECTION\" nextest-archive-integration",
        "xtask selected-cargo --selection \"$RUST_TEST_SELECTION\" nextest-archive-rest-api",
        "xtask selected-cargo --selection \"$RUST_TEST_SELECTION\" nextest-archive-e2e",
    ] {
        assert!(
            archive_text.contains(archive_alias),
            "the archive step lost {archive_alias}"
        );
    }
    // The build job no longer executes tests: a cargo test or nextest run
    // line here would mean the monolith crept back.
    assert!(
        !archive_text.contains("cargo test ")
            && !archive_text.contains("cargo nextest-integration"),
        "the build job still executes tests instead of only building and archiving"
    );
    for upload_name in [
        "Upload unit test archive",
        "Upload integration test archive",
        "Upload REST test archive",
        "Upload E2E test archive",
    ] {
        let upload_step = find_step_by_name(&build_steps, upload_name);
        let upload_configuration = upload_step
            .get("with")
            .expect("an archive upload must configure its inputs");
        assert_eq!(
            required_text(upload_configuration, "if-no-files-found", upload_name),
            "error",
            "{upload_name} must fail when the archive is missing"
        );
        assert_eq!(
            required_u64(upload_configuration, "retention-days", upload_name),
            1,
            "{upload_name} archives are transient and must expire quickly"
        );
        assert_eq!(
            required_u64(upload_configuration, "compression-level", upload_name),
            0,
            "{upload_name} payload is already zstd-compressed"
        );
    }
}

#[test]
fn archive_aliases_carry_the_selections_the_compile_step_builds() {
    // The aliases list no packages: `cargo xtask lane-cargo` builds each from
    // the packages' declared lanes (issue #2473, Step 6). The compile alias and
    // the integration archive naming one lane is what keeps their package
    // lists identical; if they drifted, the lanes would run filters against
    // binaries the compile step's timing and native-progress attribution
    // never saw.
    assert_eq!(
        lane_of_alias("nextest-archive-integration"),
        lane_of_alias("test-integration"),
        "the nextest-archive-integration alias must carry the identical selection as test-integration"
    );
    assert!(
        packages_in_lane(&lane_of_alias("test-integration")).contains(&"memory-policy".to_owned())
    );
    assert!(lane_table_text().contains("--lib --test integration_tests"));
}

#[test]
fn every_tier_lane_runs_its_own_archive_without_compiling() {
    let workflow = workflow_contract();
    for (lane_id, lane_name, run_step_name) in TIER_LANES {
        let lane = required_job(&workflow, lane_id);
        assert_eq!(
            required_text(lane, "name", &format!("job {lane_id}")),
            lane_name,
            "the {lane_id} lane must report its tier name"
        );
        assert_eq!(
            required_text(lane, "runs-on", &format!("job {lane_id}")),
            MACOS_RUNNER_LABEL,
            "the {lane_id} lane runs the compiled macOS binaries"
        );
        assert!(
            required_u64(lane, "timeout-minutes", &format!("job {lane_id}")) <= 10,
            "the {lane_id} lane exceeded its hard cap"
        );
        // The lane's `if` names no status function, so GitHub still adds
        // success(): a failed build skips both lanes and a legitimately
        // skipped build skips them with it; the verdict owns the fail-closed
        // distinction. The one condition leaves the lane out of a
        // default-branch run that only publishes, and keeps it when the
        // classifier gave no answer.
        assert_eq!(
            lane.get("if").and_then(Value::as_str),
            Some(TEST_RUNS_GATE),
            "the {lane_id} lane must keep the default success() gate and the publishing-only exception alone"
        );
        let lane_steps = steps_of(lane, lane_id);
        for step in &lane_steps {
            if let Some(step_text) = step.get("run").and_then(Value::as_str) {
                assert!(
                    !step_text
                        .lines()
                        .any(|line| line.trim_start().starts_with("cargo test")
                            || line.trim_start().starts_with("cargo build")),
                    "the {lane_id} lane compiles instead of running its archive"
                );
            }
        }
        let run_step = find_step_by_name(&lane_steps, run_step_name);
        let run_text = run_text_of(run_step, lane_id);
        assert!(
            run_text.contains("--archive-file"),
            "the {lane_id} lane runs without its build archive"
        );
    }
}

#[test]
fn every_tier_lane_applies_its_kind_and_archive_filters() {
    let workflow = workflow_contract();
    // Tier-specific filters: unit tests take the lib kind plus the harness
    // fixtures archive, integration tests take the test kind, and REST and
    // E2E run their whole archives.
    let unit_steps = steps_of(required_job(&workflow, "unit-tests"), "unit-tests");
    let unit_text = run_text_of(
        find_step_by_name(&unit_steps, "Run Unit tests from the build archive"),
        "unit",
    );
    assert!(
        unit_text.contains("-E 'kind(lib)'") && unit_text.contains("unit-lib.tar.zst"),
        "the unit lane lost its lib-kind filter or lean unit-lib archive"
    );
    let build_steps = steps_of(required_job(&workflow, "rust-core"), "rust-core");
    assert_unit_lane_reads_the_metallib_from_its_archive(
        &unit_steps,
        unit_text,
        &build_steps,
        &nextest_configuration_text(),
    );
    let integration_steps = steps_of(
        required_job(&workflow, "integration-tests"),
        "integration-tests",
    );
    let integration_text = run_text_of(
        find_step_by_name(
            &integration_steps,
            "Run Integration tests from the build archive",
        ),
        "integration",
    );
    assert!(
        integration_text.contains("-E 'kind(test)'"),
        "the integration lane lost its test-kind filter"
    );
    assert_selected_integration_steps_follow_their_flags(&integration_steps);
    let rest_text = run_text_of(
        find_step_by_name(
            &integration_steps,
            "Run REST contracts from the build archive",
        ),
        "rest",
    );
    // The REST lane runs its whole archive (issue #1728): a filtered subset
    // skipped 157 of 172 contracts and let fixture drift pass CI.
    assert!(
        rest_text.contains("rest-api.tar.zst") && rest_text.contains("--no-fail-fast"),
        "the REST lane is not running its whole archive with --no-fail-fast"
    );
    // Only the command line is inspected: the step's comment explains the
    // filter it replaced and would trip a whole-text search.
    let mut rest_command_lines = Vec::new();
    for line in rest_text.lines() {
        if line.trim_start().starts_with("cargo-nextest") {
            rest_command_lines.push(line);
        }
    }
    assert_eq!(
        rest_command_lines.len(),
        1,
        "the REST lane should run exactly one cargo-nextest command"
    );
    assert!(
        !rest_command_lines[0].contains(" -E ") && !rest_command_lines[0].contains(" library"),
        "the REST lane filters its archive again instead of running every contract"
    );
    let e2e_text = run_text_of(
        find_step_by_name(
            &integration_steps,
            "Run End-to-end journeys from the build archive",
        ),
        "e2e",
    );
    assert!(
        e2e_text.contains("e2e.tar.zst"),
        "the E2E lane is not running its own archive"
    );
}

const NEXTEST_INSTALL_ACTION: &str = "taiki-e/install-action";
const NEXTEST_TOOL_PREFIX: &str = "cargo-nextest@";

/// `cargo-nextest@0.9.149` pins an exact dotted release; a bare tool name or
/// a partial version would float to whatever the action manifest calls latest.
fn is_exact_nextest_tool_pin(tool_text: &str) -> bool {
    let Some(pinned_version) = tool_text.strip_prefix(NEXTEST_TOOL_PREFIX) else {
        return false;
    };
    let version_components: Vec<&str> = pinned_version.split('.').collect();
    let has_three_components = version_components.len() == 3;
    let mut every_component_is_numeric = true;
    for version_component in &version_components {
        let is_numeric = !version_component.is_empty()
            && version_component.bytes().all(|byte| byte.is_ascii_digit());
        every_component_is_numeric = every_component_is_numeric && is_numeric;
    }
    has_three_components && every_component_is_numeric
}

#[test]
fn should_accept_only_exact_three_component_nextest_pins() {
    assert!(is_exact_nextest_tool_pin("cargo-nextest@0.9.149"));
    assert!(!is_exact_nextest_tool_pin("cargo-nextest"));
    assert!(!is_exact_nextest_tool_pin("cargo-nextest@"));
    assert!(!is_exact_nextest_tool_pin("cargo-nextest@0.9"));
    assert!(!is_exact_nextest_tool_pin("cargo-nextest@0.9.x"));
    assert!(!is_exact_nextest_tool_pin("cargo-nextest@0.9.149.1"));
    assert!(!is_exact_nextest_tool_pin("sccache@0.9.149"));
}

// cargo-nextest is provisioned by install-action, which verifies the release
// digest it carries inside the pinned action commit. The build job and every
// tier lane must use the identical SHA-pinned reference and exact tool pin so
// archives are produced and consumed by the same verified binary, and the
// cargo-binstall fallback stays disabled so a missing release fails instead
// of compiling or fetching an unverified binary.
#[test]
fn should_provision_cargo_nextest_through_one_sha_pinned_verified_install_action() {
    let workflow = workflow_contract();
    let mut first_provision_reference: Option<(String, String)> = None;
    for job_id in ["rust-core", "unit-tests", "integration-tests"] {
        let job_steps = steps_of(required_job(&workflow, job_id), job_id);
        let provision_step = find_step_by_name(&job_steps, "Provision pinned cargo-nextest");
        let provision_reference = assert_verified_nextest_provisioning(provision_step, job_id);
        match &first_provision_reference {
            None => first_provision_reference = Some(provision_reference),
            Some(expected_reference) => assert_eq!(
                &provision_reference, expected_reference,
                "job {job_id} provisions a different action or nextest release than rust-core"
            ),
        }
    }
    assert_nextest_configuration_keeps_archive_budgets();
}

/// Returns the (action reference, tool pin) pair so the caller can require
/// every job to agree on both.
fn assert_verified_nextest_provisioning(provision_step: &Value, job_id: &str) -> (String, String) {
    let uses_text = required_text(provision_step, "uses", job_id);
    assert!(
        is_pinned_action_reference(uses_text, NEXTEST_INSTALL_ACTION),
        "job {job_id} must provision cargo-nextest through a SHA-pinned {NEXTEST_INSTALL_ACTION}, got {uses_text}"
    );
    let provision_inputs = required_field(provision_step, "with", job_id);
    let tool_text = required_text(provision_inputs, "tool", job_id);
    assert!(
        is_exact_nextest_tool_pin(tool_text),
        "job {job_id} must pin an exact cargo-nextest release, got {tool_text}"
    );
    assert_eq!(
        required_text(provision_inputs, "fallback", job_id),
        "none",
        "job {job_id} must disable the unverified install fallback"
    );
    assert!(
        provision_inputs.get("checksum").is_none(),
        "job {job_id} must keep install-action checksum verification at its enabled default"
    );
    (uses_text.to_owned(), tool_text.to_owned())
}

// The per-test hang budget stays configured for archive runs.
fn nextest_configuration_text() -> String {
    std::fs::read_to_string(contract_support::repository_root().join(".config/nextest.toml"))
        .expect("the nextest configuration should be readable")
}

fn assert_nextest_configuration_keeps_archive_budgets() {
    let nextest_configuration = nextest_configuration_text();
    assert!(
        nextest_configuration.contains("slow-timeout")
            && nextest_configuration.contains("terminate-after")
            && nextest_configuration.contains("archive.include"),
        "the nextest configuration lost its hang budget or its archive-included binaries"
    );
}

/// Cargo unifies features per command, so a lane's archive built with a different
/// package list recompiles what the build step just compiled.
#[test]
fn should_compile_and_archive_every_lane_with_one_package_list() {
    let compile_lane = lane_of_alias("test-integration");
    let compile_packages = packages_in_lane(&compile_lane);
    assert!(compile_packages.contains(&"rest-contract".to_owned()));
    assert!(compile_packages.contains(&"astronomical-e2e".to_owned()));
    for archive_alias in [
        "nextest-archive-unit-lib",
        "nextest-archive-integration",
        "nextest-archive-rest-api",
        "nextest-archive-e2e",
    ] {
        assert_eq!(
            lane_of_alias(archive_alias),
            compile_lane,
            "{archive_alias} must carry the compile step's package list"
        );
    }
    let workflow = workflow_contract();
    let compile_steps = steps_of(required_job(&workflow, "rust-core"), "rust-core");
    let compile_step = find_step_by_name(&compile_steps, "Compile integration lane tests");
    let compile_text = run_text_of(compile_step, "compile-integration");
    assert!(
        compile_text.contains(
            "xtask selected-cargo --selection \"$RUST_TEST_SELECTION\" test-integration --timings --no-run --test rest_api_tests --test e2e"
        ),
        "the integration, REST and E2E lanes must compile in one command"
    );
}

/// The lane a lane alias builds its command from, read from the lane table
/// after checking `.cargo/config.toml` makes the alias a lane call.
fn lane_of_alias(alias_name: &str) -> String {
    let cargo_config =
        std::fs::read_to_string(contract_support::repository_root().join(".cargo/config.toml"))
            .expect("the cargo config should be readable");
    let expected_alias_line = format!(r#"{alias_name} = "xtask lane-cargo {alias_name}""#);
    assert!(
        cargo_config
            .lines()
            .any(|config_line| config_line == expected_alias_line),
        "{alias_name} should be a lane alias"
    );
    let lane_table = lane_table_text();
    let alias_entry = format!(r#"alias_name: "{alias_name}","#);
    let entry_start = lane_table
        .find(&alias_entry)
        .unwrap_or_else(|| panic!("the lane table should define {alias_name}"));
    let lane_line = lane_table[entry_start..]
        .lines()
        .nth(1)
        .expect("a lane entry names its lane on the next line");
    lane_line
        .trim()
        .trim_start_matches("lane_name: \"")
        .trim_end_matches("\",")
        .to_owned()
}

fn lane_table_text() -> String {
    std::fs::read_to_string(contract_support::repository_root().join("xtask/src/ci/test_lanes.rs"))
        .expect("the test lane table should be readable")
}

/// Every workspace package whose manifest declares `lane_name`.
fn packages_in_lane(lane_name: &str) -> Vec<String> {
    let lane_entry = format!("\"{lane_name}\"");
    let mut package_names = Vec::new();
    for manifest_path in contract_support::package_manifests::package_manifest_paths() {
        let Ok(manifest_text) = std::fs::read_to_string(&manifest_path) else {
            continue;
        };
        let declares_lane = manifest_text.lines().any(|manifest_line| {
            manifest_line.starts_with("test-lanes = [") && manifest_line.contains(&lane_entry)
        });
        let package_name = manifest_text
            .lines()
            .find_map(|manifest_line| manifest_line.strip_prefix("name = \""))
            .map(|name_text| name_text.trim_end_matches('"').to_owned());
        if let (true, Some(package_name)) = (declares_lane, package_name) {
            package_names.push(package_name);
        }
    }
    assert!(
        !package_names.is_empty(),
        "the {lane_name} lane should hold packages"
    );
    package_names
}

/// Both compile with their own features, so they rebuild crates. In the build job
/// every test lane would wait on them, and removing them outright would lose the proof
/// that the daemon builds as a release does and the fixture library's tests. The
/// daemon builds alone on demand (`workflow_dispatch`), and every crate is
/// checked alone beside it without consuming a nightly macOS runner slot; the
/// fixture tests run beside the build job when the fixture library changes.
#[test]
fn should_keep_the_standalone_builds_out_of_the_build_job() {
    let workflow = workflow_contract();
    let standalone_daemon_workflow = contract_support::standalone_daemon_workflow_contract();
    let standalone_triggers = triggers_of(&standalone_daemon_workflow);
    assert!(standalone_triggers.get("workflow_dispatch").is_some());
    assert!(
        standalone_triggers.get("schedule").is_none(),
        "standalone-daemon-build.yml must stay on-demand without a schedule"
    );
    let standalone_daemon_steps = steps_of(
        required_job(&standalone_daemon_workflow, "standalone-daemon"),
        "standalone-daemon",
    );
    let daemon_step = find_step_by_name(
        &standalone_daemon_steps,
        "Build the daemon on its own features",
    );
    assert!(
        run_text_of(daemon_step, "daemon-standalone-build")
            .contains("cargo build --locked --bins -p astronomical-daemon")
    );
    let native_archive_step = find_step_by_name(
        &standalone_daemon_steps,
        "Provision verified native dependencies",
    );
    let native_archive_run = run_text_of(native_archive_step, "native-archive-provisioning");
    assert!(native_archive_run.contains("cargo xtask bootstrap-native-dependencies"));
    assert!(native_archive_run.contains("cargo xtask provision-bindgen-headers"));
    let crate_check_step = find_step_by_name(
        &standalone_daemon_steps,
        "Check each crate on its own features",
    );
    assert!(
        run_text_of(crate_check_step, "crates-alone-check")
            .contains("cargo xtask check-crates-alone")
    );
    let parallel_steps = steps_of(required_job(&workflow, "neural-engine"), "neural-engine");
    let fixture_step = find_step_by_name(&parallel_steps, "Run the shared test-fixture unit tests");
    assert!(
        run_text_of(fixture_step, "test-fixture-unit-tests")
            .contains("cargo test-test-harness-fixtures")
    );
    let build_steps = steps_of(required_job(&workflow, "rust-core"), "rust-core");
    let compile_step = find_step_by_name(&build_steps, "Compile integration lane tests");
    let compile_text = run_text_of(compile_step, "compile-integration-tests");
    assert!(!compile_text.contains("--bins"));
    let pull_request_workflow_text = std::fs::read_to_string(
        contract_support::repository_root().join(".github/workflows/ci.yml"),
    )
    .unwrap();
    assert!(
        !pull_request_workflow_text.contains("check-crates-alone"),
        "checking each crate alone is ~115 cargo runs: it belongs to on-demand workflow_dispatch and local checks (#2536)"
    );
    assert!(!compile_text.contains("test-test-harness-fixtures"));
    let parallel_needs = required_field(
        required_job(&workflow, "neural-engine"),
        "needs",
        "job neural-engine",
    );
    assert_eq!(
        parallel_needs.as_str(),
        Some("detect-changes"),
        "waiting on the build job would put these back on the critical path"
    );
}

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
    let contract_targets = workflow_contract_targets(&xtask_manifest_text);
    assert!(contract_targets.contains(&"workflow_xtask_binary_contract"));
    let workflow = workflow_contract();
    let lane_steps = steps_of(
        required_job(&workflow, "config-contracts"),
        "config-contracts",
    );
    let lane_step = find_step_by_name(&lane_steps, "Run workflow contracts");
    let lane_text = run_text_of(lane_step, "config-contracts");
    assert_eq!(
        contract_targets_missing_from_lane(&contract_targets, lane_text),
        Vec::<&str>::new()
    );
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
