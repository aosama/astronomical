use std::fs;

use super::{
    PlacementCheck, forget_placement_verified, placement_check_for, record_placement_verified,
};

const PLACEMENT_ENVIRONMENT: &str = "macOS 27.0.1 (26A434) on Mac99,1";

#[test]
fn should_record_forget_and_isolate_verified_program_placements_beside_program_bundles() {
    assert_eq!(
        crate::host_description::host_environment_of("27.0.1", "26A434", "Mac99,1"),
        PLACEMENT_ENVIRONMENT
    );

    let set_directory = tempfile::tempdir().expect("a scratch directory");
    let kept_program_path = set_directory.path().join("layer-7.mlmodelc");
    let sibling_program_path = set_directory.path().join("layer-10.mlmodelc");
    fs::create_dir_all(&kept_program_path).expect("a program folder");

    assert_eq!(
        placement_check_for(&kept_program_path, Some(PLACEMENT_ENVIRONMENT)),
        PlacementCheck::Required
    );

    record_placement_verified(&kept_program_path, PLACEMENT_ENVIRONMENT);
    assert_eq!(
        placement_check_for(&kept_program_path, Some(PLACEMENT_ENVIRONMENT)),
        PlacementCheck::AlreadyProven
    );
    assert!(
        set_directory
            .path()
            .join("layer-7.placement-verified")
            .is_file()
    );
    assert_eq!(
        fs::read_dir(&kept_program_path)
            .expect("the program folder lists")
            .count(),
        0
    );
    assert_eq!(
        placement_check_for(&sibling_program_path, Some(PLACEMENT_ENVIRONMENT)),
        PlacementCheck::Required
    );

    fs::write(
        set_directory.path().join("layer-7.placement-verified"),
        format!("{PLACEMENT_ENVIRONMENT}\n"),
    )
    .expect("trailing-newline record writes");
    assert_eq!(
        placement_check_for(&kept_program_path, Some(PLACEMENT_ENVIRONMENT)),
        PlacementCheck::AlreadyProven
    );

    forget_placement_verified(&kept_program_path);
    forget_placement_verified(&kept_program_path);
    assert_eq!(
        placement_check_for(&kept_program_path, Some(PLACEMENT_ENVIRONMENT)),
        PlacementCheck::Required
    );
}

#[test]
fn should_require_placement_check_on_mismatched_unknown_empty_or_unwritable_records() {
    let set_directory = tempfile::tempdir().expect("a scratch directory");
    let kept_program_path = set_directory.path().join("layer-7.mlmodelc");

    for stale_environment in [
        "macOS 27.0.1 (26A400) on Mac99,1",
        "macOS 27.0.1 (26A434) on Mac98,2",
    ] {
        record_placement_verified(&kept_program_path, stale_environment);
        assert_eq!(
            placement_check_for(&kept_program_path, Some(PLACEMENT_ENVIRONMENT)),
            PlacementCheck::Required
        );
    }

    record_placement_verified(&kept_program_path, PLACEMENT_ENVIRONMENT);
    assert_eq!(
        placement_check_for(&kept_program_path, None),
        PlacementCheck::Required
    );

    record_placement_verified(&kept_program_path, "");
    assert_eq!(
        placement_check_for(&kept_program_path, Some("")),
        PlacementCheck::Required
    );

    let unwritable_program_path = set_directory.path().join("absent-set/layer-7.mlmodelc");
    record_placement_verified(&unwritable_program_path, PLACEMENT_ENVIRONMENT);
    assert_eq!(
        placement_check_for(&unwritable_program_path, Some(PLACEMENT_ENVIRONMENT)),
        PlacementCheck::Required
    );
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the macOS system tools")]
fn should_describe_this_process_environment_once() {
    let placement_environment =
        crate::host_description::current_host_environment().expect("macOS describes itself");

    assert!(placement_environment.starts_with("macOS "));
    assert!(placement_environment.contains(" on "));
    assert_eq!(
        crate::host_description::current_host_environment(),
        Some(placement_environment)
    );
}
