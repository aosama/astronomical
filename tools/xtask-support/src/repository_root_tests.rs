use std::path::PathBuf;

use super::{find_workspace_root_above, take_repository_root_override_with_environment};

#[test]
fn should_prefer_explicit_flag_over_environment_and_strip_flag_pair() {
    let mut args = vec![
        "--repository-root".to_owned(),
        "/tmp/explicit".to_owned(),
        "classify-scope".to_owned(),
    ];
    let resolved = take_repository_root_override_with_environment(&mut args, Some("/tmp/env"));
    assert_eq!(resolved, Some(PathBuf::from("/tmp/explicit")));
    assert_eq!(args, vec!["classify-scope".to_owned()]);
}

#[test]
fn should_fall_back_to_non_empty_environment_override() {
    let mut args = vec!["classify-scope".to_owned()];
    assert_eq!(
        take_repository_root_override_with_environment(&mut args, Some("/tmp/env")),
        Some(PathBuf::from("/tmp/env"))
    );
    assert_eq!(
        take_repository_root_override_with_environment(&mut args, Some("")),
        None
    );
}

#[test]
fn should_find_workspace_root_above_nested_subdirectory() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        temp.path().join("Cargo.toml"),
        "[workspace]\nmembers = []\n",
    )
    .unwrap();
    let nested = temp.path().join("tools/xtask-ci/src");
    std::fs::create_dir_all(&nested).unwrap();
    let found = find_workspace_root_above(&nested).expect("workspace root found");
    assert_eq!(found, temp.path().canonicalize().unwrap());
}
