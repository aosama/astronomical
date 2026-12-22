use std::path::PathBuf;

use super::{MacTrashCommand, PathTrash, PathTrashError};

fn folder_fixture() -> (tempfile::TempDir, PathBuf) {
    let fixture_root = tempfile::tempdir().expect("fixture root should be created");
    let target_folder = fixture_root.path().join("fixture-folder");
    std::fs::create_dir(&target_folder).expect("fixture folder should be created");
    (fixture_root, target_folder)
}

#[test]
fn should_move_single_and_batched_folders_when_the_command_removes_them() {
    let (fixture_root, first_folder) = folder_fixture();
    let second_folder = fixture_root.path().join("second-folder");
    std::fs::create_dir(&second_folder).expect("second folder should be created");
    let trash_command = MacTrashCommand::at_path(PathBuf::from("/bin/rmdir"));

    assert!(trash_command.is_available());
    assert_eq!(
        trash_command.move_paths_to_trash(&[first_folder.clone(), second_folder.clone()]),
        Ok(())
    );
    assert!(!first_folder.exists());
    assert!(!second_folder.exists());
    assert_eq!(trash_command.move_paths_to_trash(&[]), Ok(()));
}

#[test]
fn should_fail_when_the_command_succeeds_but_leaves_the_folder_behind() {
    let (_fixture_root, target_folder) = folder_fixture();
    let trash_command = MacTrashCommand::at_path(PathBuf::from("/usr/bin/true"));

    assert_eq!(
        trash_command.move_to_trash(&target_folder),
        Err(PathTrashError::Failed)
    );
    assert!(target_folder.is_dir());
}

#[test]
fn should_fail_when_the_command_exits_with_an_error() {
    let (_fixture_root, target_folder) = folder_fixture();
    let trash_command = MacTrashCommand::at_path(PathBuf::from("/usr/bin/false"));

    assert_eq!(
        trash_command.move_to_trash(&target_folder),
        Err(PathTrashError::Failed)
    );
}

#[test]
fn should_report_unavailable_when_trash_executable_is_missing_or_a_directory() {
    let (fixture_root, target_folder) = folder_fixture();
    let missing_command = MacTrashCommand::at_path(PathBuf::from("/nonexistent/trash-command"));

    assert!(!missing_command.is_available());
    assert_eq!(
        missing_command.move_to_trash(&target_folder),
        Err(PathTrashError::Unavailable)
    );
    assert!(target_folder.is_dir());
    assert!(!MacTrashCommand::at_path(fixture_root.path().to_path_buf()).is_available());
}
