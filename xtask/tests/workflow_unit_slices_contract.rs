//! The unit lane's runners split the tests between them (`ci.yml`, job
//! `unit-tests`). The slices in the job's matrix must be exactly 1 to the count
//! the nextest command divides by, or some tests run on no runner while the
//! lane still reports success.

mod contract_support;

use contract_support::{
    find_step_by_name, required_field, required_job, run_text_of, steps_of, workflow_contract,
};

const UNIT_JOB_ID: &str = "unit-tests";

/// The slices a command dividing by `slice:<matrix value>/N` needs: 1 to N.
fn slices_that_cover(unit_command_text: &str) -> Vec<u64> {
    let partition_marker = "--partition \"slice:${{ matrix.test_slice }}/";
    let slice_count_text = unit_command_text
        .split_once(partition_marker)
        .expect("the unit lane must run one slice of the tests a runner")
        .1;
    let slice_count: u64 = slice_count_text
        .split('"')
        .next()
        .and_then(|digits| digits.parse().ok())
        .expect("the slice count is a whole number");
    (1..=slice_count).collect()
}

#[test]
fn should_give_every_slice_of_the_unit_tests_a_runner() {
    let workflow = workflow_contract();
    let unit_job = required_job(&workflow, UNIT_JOB_ID);
    let unit_steps = steps_of(unit_job, UNIT_JOB_ID);
    let unit_command_text = run_text_of(
        find_step_by_name(&unit_steps, "Run Unit tests from the build archive"),
        "unit",
    );
    let strategy = required_field(unit_job, "strategy", "job unit-tests");
    let matrix_slices: Vec<u64> = required_field(
        required_field(strategy, "matrix", "job unit-tests strategy"),
        "test_slice",
        "job unit-tests matrix",
    )
    .as_sequence()
    .expect("the unit lane's slices are a sequence")
    .iter()
    .map(|test_slice| test_slice.as_u64().expect("a slice is a whole number"))
    .collect();
    assert_eq!(matrix_slices, slices_that_cover(unit_command_text));
}

#[test]
fn should_let_each_slice_report_when_another_fails() {
    let workflow = workflow_contract();
    let strategy = required_field(
        required_job(&workflow, UNIT_JOB_ID),
        "strategy",
        "job unit-tests",
    );
    assert_eq!(
        required_field(strategy, "fail-fast", "job unit-tests strategy").as_bool(),
        Some(false),
        "one slice failing must not cancel the other's report"
    );
}

#[test]
fn should_name_every_slice_a_partitioned_unit_command_needs() {
    let two_slices = "nextest run --partition \"slice:${{ matrix.test_slice }}/2\"";
    let three_slices = "nextest run --partition \"slice:${{ matrix.test_slice }}/3\"\n";
    assert_eq!(slices_that_cover(two_slices), vec![1, 2]);
    assert_eq!(slices_that_cover(three_slices), vec![1, 2, 3]);
}

#[test]
#[should_panic(expected = "the unit lane must run one slice")]
fn should_refuse_a_unit_command_that_names_no_slice() {
    slices_that_cover("nextest run -E 'kind(lib)'");
}
