use std::path::Path;

use crate::offline_model_tools::cargo_run_arguments;

#[test]
fn should_build_debug_cargo_run_arguments_with_repository_root() {
    let arguments = cargo_run_arguments(
        Path::new("/workspace/astronomical"),
        "catalog-numbers",
        &[
            "org/model".to_owned(),
            "--revision".to_owned(),
            "abc123".to_owned(),
        ],
        false,
    );

    assert_eq!(
        arguments,
        vec![
            "run",
            "--manifest-path",
            "/workspace/astronomical/Cargo.toml",
            "-p",
            "offline-model-tools",
            "--",
            "--repository-root",
            "/workspace/astronomical",
            "catalog-numbers",
            "org/model",
            "--revision",
            "abc123",
        ]
    );
}

#[test]
fn should_forward_release_flag_and_preserve_subcommand_flags_verbatim() {
    let arguments = cargo_run_arguments(
        Path::new("/workspace/astronomical"),
        "replay-expert-misses",
        &[
            "--repository-root".to_owned(),
            "/custom".to_owned(),
            "--release".to_owned(),
        ],
        true,
    );

    assert_eq!(arguments[3], "--release");
    assert_eq!(
        &arguments[arguments.len() - 4..],
        &[
            "replay-expert-misses",
            "--repository-root",
            "/custom",
            "--release"
        ]
    );
}

#[test]
fn should_accept_empty_subcommand_arguments() {
    let arguments = cargo_run_arguments(
        Path::new("/workspace/astronomical"),
        "draft-vocabulary",
        &[],
        false,
    );

    assert!(!arguments.contains(&"--release".to_owned()));
    assert_eq!(
        arguments.last().map(String::as_str),
        Some("draft-vocabulary")
    );
}
