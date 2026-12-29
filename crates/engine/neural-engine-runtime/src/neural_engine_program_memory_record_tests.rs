use std::fs;

use super::{
    PROGRAM_MEMORY_RECORD_FILE_NAME, record_program_memory_bytes, recorded_program_memory_bytes,
};

const ENVIRONMENT: &str = "macOS 27.0.1 (26A434) on Mac99,1";
const WEIGHTS: u64 = 1000;

fn set_directory() -> tempfile::TempDir {
    tempfile::tempdir().expect("a scratch directory for the set")
}

/// Two readings that agree, which is what makes a record count.
fn record_agreed(set_directory: &std::path::Path, wired_bytes: u64) {
    record_program_memory_bytes(set_directory, ENVIRONMENT, WEIGHTS, wired_bytes);
    record_program_memory_bytes(set_directory, ENVIRONMENT, WEIGHTS, wired_bytes);
}

fn recorded(set_directory: &std::path::Path) -> Option<u64> {
    recorded_program_memory_bytes(set_directory, ENVIRONMENT, WEIGHTS)
}

#[test]
fn should_record_agreed_readings_keep_lower_value_and_enforce_agreement_window() {
    let first_dir = set_directory();
    record_program_memory_bytes(first_dir.path(), ENVIRONMENT, WEIGHTS, 1300);
    assert_eq!(recorded(first_dir.path()), None);
    record_program_memory_bytes(first_dir.path(), ENVIRONMENT, WEIGHTS, 1310);
    assert_eq!(recorded(first_dir.path()), Some(1300));
    assert_eq!(
        fs::read_dir(first_dir.path())
            .expect("the set directory reads")
            .count(),
        1
    );

    let boundary_dir = set_directory();
    record_program_memory_bytes(boundary_dir.path(), ENVIRONMENT, WEIGHTS, 1700);
    record_program_memory_bytes(boundary_dir.path(), ENVIRONMENT, WEIGHTS, 1600);
    assert_eq!(recorded(boundary_dir.path()), Some(1600));

    let disagreed_dir = set_directory();
    record_program_memory_bytes(disagreed_dir.path(), ENVIRONMENT, WEIGHTS, 1701);
    record_program_memory_bytes(disagreed_dir.path(), ENVIRONMENT, WEIGHTS, 1600);
    assert_eq!(recorded(disagreed_dir.path()), None);

    let outlier_dir = set_directory();
    record_program_memory_bytes(outlier_dir.path(), ENVIRONMENT, WEIGHTS, 9000);
    record_program_memory_bytes(outlier_dir.path(), ENVIRONMENT, WEIGHTS, 1300);
    assert_eq!(recorded(outlier_dir.path()), None);
    record_program_memory_bytes(outlier_dir.path(), ENVIRONMENT, WEIGHTS, 1310);
    assert_eq!(recorded(outlier_dir.path()), Some(1300));

    let floor_dir = set_directory();
    record_agreed(floor_dir.path(), WEIGHTS);
    assert_eq!(recorded(floor_dir.path()), Some(WEIGHTS));
}

#[test]
fn should_invalidate_record_when_missing_below_weights_or_mismatched_environment_or_weights() {
    let scratch_dir = set_directory();
    assert_eq!(recorded(scratch_dir.path()), None);

    let missing_directory = scratch_dir.path().join("gone");
    record_program_memory_bytes(&missing_directory, ENVIRONMENT, WEIGHTS, 1300);
    assert_eq!(recorded(&missing_directory), None);

    record_agreed(scratch_dir.path(), 1300);
    assert_eq!(
        recorded_program_memory_bytes(scratch_dir.path(), "macOS 28.0 (27A1) on Mac99,1", WEIGHTS,),
        None
    );
    assert_eq!(
        recorded_program_memory_bytes(scratch_dir.path(), ENVIRONMENT, WEIGHTS - 1),
        None
    );

    let below_weights_dir = set_directory();
    record_agreed(below_weights_dir.path(), WEIGHTS - 1);
    assert_eq!(recorded(below_weights_dir.path()), None);
}

#[test]
fn should_return_none_when_program_memory_record_file_is_truncated_or_corrupted() {
    let scratch_dir = set_directory();
    for damaged_record in [
        String::new(),
        "not a record".to_owned(),
        format!("{ENVIRONMENT}\n{WEIGHTS}\n"),
        format!("{ENVIRONMENT}\n{WEIGHTS}\nthirteen\nagreed\n"),
        format!("{ENVIRONMENT}\n{WEIGHTS}\n1300\nmaybe\n"),
    ] {
        fs::write(
            scratch_dir.path().join(PROGRAM_MEMORY_RECORD_FILE_NAME),
            damaged_record,
        )
        .expect("the damaged record writes");
        assert_eq!(recorded(scratch_dir.path()), None);
    }
}
