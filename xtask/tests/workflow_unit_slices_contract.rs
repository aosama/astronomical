//! The unit lane splits compilation across `unit-build` (`build_slice: 1..=B`)
//! and execution across `unit-tests` (`test_slice: 1..=(B * P)`), where each
//! build archive is partitioned across `P` unit-test runners. The runner count
//! must equal `B * P` so every test in every compiled slice runs on exactly
//! one runner.

mod contract_support;

use contract_support::{
    find_step_by_id, find_step_by_name, is_pinned_action_reference, repository_root,
    required_field, required_job, required_text, run_text_of, steps_of, workflow_contract,
};

const UNIT_BUILD_JOB_ID: &str = "unit-build";
const UNIT_TESTS_JOB_ID: &str = "unit-tests";

fn per_archive_partition_divisor(unit_command_text: &str) -> u64 {
    let (_, after_partition) = unit_command_text
        .split_once("--partition \"slice:")
        .expect("the unit lane must partition each archive across its runners");
    let (_, after_slash) = after_partition
        .split_once('/')
        .expect("a nextest slice partition names a divisor after '/'");
    after_slash
        .split('"')
        .next()
        .and_then(|digits| digits.parse().ok())
        .expect("the slice divisor is a whole number")
}

#[test]
fn should_give_every_slice_of_the_unit_tests_a_runner() {
    let workflow = workflow_contract();
    let unit_build_job = required_job(&workflow, UNIT_BUILD_JOB_ID);
    let build_slices: Vec<u64> = required_field(
        required_field(
            required_field(unit_build_job, "strategy", "job unit-build"),
            "matrix",
            "job unit-build strategy",
        ),
        "build_slice",
        "job unit-build matrix",
    )
    .as_sequence()
    .expect("unit-build slices are a sequence")
    .iter()
    .map(|slice| slice.as_u64().expect("a build slice is a whole number"))
    .collect();
    assert_eq!(
        build_slices,
        (1..=build_slices.len() as u64).collect::<Vec<_>>()
    );

    let unit_job = required_job(&workflow, UNIT_TESTS_JOB_ID);
    let unit_steps = steps_of(unit_job, UNIT_TESTS_JOB_ID);
    let unit_command_text = run_text_of(
        find_step_by_name(&unit_steps, "Run Unit tests from the build archive"),
        "unit",
    );
    let divisor = per_archive_partition_divisor(unit_command_text);
    let expected_total_slices = (build_slices.len() as u64) * divisor;
    let matrix_slices: Vec<u64> = required_field(
        required_field(
            required_field(unit_job, "strategy", "job unit-tests"),
            "matrix",
            "job unit-tests strategy",
        ),
        "test_slice",
        "job unit-tests matrix",
    )
    .as_sequence()
    .expect("the unit lane's slices are a sequence")
    .iter()
    .map(|test_slice| test_slice.as_u64().expect("a slice is a whole number"))
    .collect();
    assert_eq!(
        matrix_slices,
        (1..=expected_total_slices).collect::<Vec<_>>()
    );
}

#[test]
fn should_let_each_slice_report_when_another_fails() {
    let workflow = workflow_contract();
    for job_id in [UNIT_BUILD_JOB_ID, UNIT_TESTS_JOB_ID] {
        let strategy = required_field(required_job(&workflow, job_id), "strategy", job_id);
        assert_eq!(
            required_field(strategy, "fail-fast", job_id).as_bool(),
            Some(false),
            "{job_id}: one slice failing must not cancel the other's report"
        );
    }
}

#[test]
fn should_read_the_per_archive_divisor_from_nextest_partition_flag() {
    assert_eq!(
        per_archive_partition_divisor("nextest run --partition \"slice:${{ expr }}/2\""),
        2
    );
    assert_eq!(
        per_archive_partition_divisor("nextest run --partition \"slice:1/4\"\n"),
        4
    );
}

#[test]
#[should_panic(expected = "the unit lane must partition")]
fn should_refuse_a_unit_command_that_names_no_slice() {
    per_archive_partition_divisor("nextest run -E 'kind(lib)'");
}

#[test]
fn should_provision_pinned_sccache_in_unit_build_when_xtask_binary_was_restored() {
    let workflow = workflow_contract();
    let unit_build_steps = steps_of(
        required_job(&workflow, UNIT_BUILD_JOB_ID),
        UNIT_BUILD_JOB_ID,
    );
    let provision_xtask_step = find_step_by_id(&unit_build_steps, "provision-xtask");
    assert_eq!(
        required_text(provision_xtask_step, "uses", "unit-build provision-xtask"),
        "./.github/actions/provision-xtask"
    );

    let sccache_step = find_step_by_name(&unit_build_steps, "Provision pinned sccache");
    let condition = required_text(sccache_step, "if", "unit-build Provision pinned sccache");
    assert!(
        condition.contains("steps.provision-xtask.outputs.sccache_ready != 'true'"),
        "unit-build must provision sccache whenever provision-xtask restored a prebuilt xtask binary"
    );
    assert!(
        is_pinned_action_reference(
            required_text(sccache_step, "uses", "unit-build Provision pinned sccache"),
            "taiki-e/install-action"
        ),
        "unit-build sccache must use SHA-pinned taiki-e/install-action"
    );
    let tool_pins_text =
        std::fs::read_to_string(repository_root().join("third-party/tool-pins/Cargo.toml"))
            .expect("the tool-pin manifest should be readable");
    let pinned_sccache = tool_pins_text
        .lines()
        .find_map(|line| line.strip_prefix("sccache = { version = \"="))
        .and_then(|rest| rest.split('"').next())
        .expect("tool-pins pins sccache");
    let inputs = required_field(sccache_step, "with", "unit-build Provision pinned sccache");
    assert_eq!(
        required_text(inputs, "tool", "unit-build Provision pinned sccache"),
        format!("sccache@{pinned_sccache}")
    );
    assert_eq!(
        required_text(inputs, "fallback", "unit-build Provision pinned sccache"),
        "none"
    );
}
