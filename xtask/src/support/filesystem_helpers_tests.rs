use super::{create_directory, rename_path, write_text_file};

#[test]
fn should_create_write_and_rename_files_with_contextual_errors() {
    let scratch_directory = tempfile::tempdir().expect("tempdir should create");
    let nested_directory = scratch_directory.path().join("nested/dir");

    // Positive + edge (idempotent second call on existing directory).
    create_directory(&nested_directory).expect("nested directory should be created");
    create_directory(&nested_directory).expect("existing directory should succeed");

    let source_path = nested_directory.join("draft.txt");
    let destination_path = nested_directory.join("published.txt");
    write_text_file(&source_path, "hello").expect("text file should write");
    rename_path(&source_path, &destination_path).expect("file should rename");
    assert_eq!(
        std::fs::read_to_string(&destination_path).expect("renamed file should read"),
        "hello"
    );

    // Negative: missing source path, writing onto a directory, creating under a regular file.
    let missing_rename_error =
        rename_path(&source_path, &destination_path).expect_err("missing source must fail");
    assert!(missing_rename_error.contains("could not move"));

    let directory_write_error =
        write_text_file(&nested_directory, "bad").expect_err("writing to directory must fail");
    assert!(directory_write_error.contains("could not write"));

    let file_parent_error = create_directory(&destination_path.join("child"))
        .expect_err("creating dir under file must fail");
    assert!(file_parent_error.contains("could not create"));
}
