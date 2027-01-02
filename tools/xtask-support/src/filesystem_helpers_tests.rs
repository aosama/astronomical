use super::{create_directory, rename_path, write_bytes_atomically, write_text_file};

#[test]
fn should_create_write_and_rename_files_with_contextual_errors() {
    let temp = tempfile::tempdir().expect("tempdir");
    let nested = temp.path().join("a/b");
    create_directory(&nested).expect("dir created");
    let source = nested.join("from.txt");
    let destination = nested.join("to.txt");
    write_text_file(&source, "hello").expect("written");
    rename_path(&source, &destination).expect("renamed");
    assert_eq!(std::fs::read_to_string(&destination).unwrap(), "hello");
    assert!(rename_path(&source, &destination).is_err());
}

#[test]
fn should_write_bytes_atomically_without_leaving_staging_file() {
    let temp = tempfile::tempdir().expect("tempdir");
    let target = temp.path().join("nested/state.json");
    write_bytes_atomically(&target, b"{\"ok\":true}").expect("atomic write");
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "{\"ok\":true}");
    let entries: Vec<_> = std::fs::read_dir(target.parent().unwrap())
        .unwrap()
        .flatten()
        .collect();
    assert_eq!(entries.len(), 1);
}
