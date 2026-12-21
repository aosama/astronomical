use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::command_dispatch::{
    USAGE, USAGE_LEAD, XTASK_COMMANDS, dispatch_xtask_command, registered_command_names,
    take_repository_root_override_with_environment, usage_command_names,
};

#[test]
fn should_register_unique_non_empty_xtask_command_names() {
    let mut seen_names = BTreeSet::new();
    for command_entry in XTASK_COMMANDS {
        assert!(
            !command_entry.command_name.trim().is_empty(),
            "registered command names must not be empty"
        );
        assert!(
            seen_names.insert(command_entry.command_name),
            "duplicate xtask command entry `{}`",
            command_entry.command_name
        );
    }
    assert_eq!(seen_names.len(), XTASK_COMMANDS.len());
}

#[test]
fn should_keep_usage_synopsis_commands_in_one_to_one_parity_with_dispatch_table() {
    let usage_commands = usage_command_names(USAGE).expect("USAGE must parse cleanly");
    let registered_commands = registered_command_names();

    let missing_from_usage: Vec<_> = registered_commands.difference(&usage_commands).collect();
    let stale_in_usage: Vec<_> = usage_commands.difference(&registered_commands).collect();
    assert!(
        missing_from_usage.is_empty() && stale_in_usage.is_empty(),
        "USAGE and XTASK_COMMANDS drifted: missing_from_usage={missing_from_usage:?}, stale_in_usage={stale_in_usage:?}"
    );
}

#[test]
fn should_extract_usage_commands_without_splitting_bracketed_flag_choices() {
    let sample_usage = format!(
        "{USAGE_LEAD}provision-bindgen-headers [--verify-headers | --print-patch-list] | test-run (--test TARGET | --lib | --tests) | measure --list | measure NAME"
    );
    let parsed_names = usage_command_names(&sample_usage).expect("sample usage should parse");
    let expected_names = BTreeSet::from([
        "measure".to_owned(),
        "provision-bindgen-headers".to_owned(),
        "test-run".to_owned(),
    ]);
    assert_eq!(parsed_names, expected_names);

    assert!(usage_command_names("wrong prefix").is_err());
    assert!(usage_command_names(&format!("{USAGE_LEAD}app dev | ")).is_err());
    assert!(usage_command_names(&format!("{USAGE_LEAD}app [--unclosed")).is_err());
    assert!(usage_command_names(&format!("{USAGE_LEAD}app --unopened]")).is_err());
    assert!(usage_command_names(&format!("{USAGE_LEAD}app (--unclosed")).is_err());
    assert!(usage_command_names(&format!("{USAGE_LEAD}app --unopened)")).is_err());
}

#[test]
fn should_prefer_explicit_repository_root_flag_over_disposable_environment_root() {
    let mut leading_flag_arguments = vec![
        "--repository-root".to_owned(),
        "/custom/workspace".to_owned(),
        "check-cargo-citations".to_owned(),
    ];
    let resolved_root = take_repository_root_override_with_environment(
        &mut leading_flag_arguments,
        Some("/disposable/env/root"),
    );
    assert_eq!(resolved_root, Some(PathBuf::from("/custom/workspace")));
    assert_eq!(leading_flag_arguments, vec!["check-cargo-citations"]);

    let mut trailing_flag_arguments = vec![
        "source-size".to_owned(),
        "--staged".to_owned(),
        "--repository-root".to_owned(),
        "/trailing/workspace".to_owned(),
    ];
    let trailing_root =
        take_repository_root_override_with_environment(&mut trailing_flag_arguments, None);
    assert_eq!(trailing_root, Some(PathBuf::from("/trailing/workspace")));
    assert_eq!(trailing_flag_arguments, vec!["source-size", "--staged"]);

    let mut no_flag_arguments = vec!["check-architecture".to_owned()];
    assert_eq!(
        take_repository_root_override_with_environment(
            &mut no_flag_arguments,
            Some("/disposable/env/root"),
        ),
        Some(PathBuf::from("/disposable/env/root"))
    );
    assert_eq!(
        take_repository_root_override_with_environment(&mut no_flag_arguments, Some("")),
        None
    );

    let mut dangling_flag_arguments =
        vec!["source-size".to_owned(), "--repository-root".to_owned()];
    assert_eq!(
        take_repository_root_override_with_environment(&mut dangling_flag_arguments, None),
        None
    );
}

#[test]
fn should_pass_repository_root_override_to_commands_formerly_in_fallback_chain() {
    let temporary_repository = tempfile::tempdir().expect("tempdir should create");
    std::fs::create_dir_all(temporary_repository.path().join(".cargo"))
        .expect(".cargo directory should create");
    std::fs::write(
        temporary_repository.path().join(".cargo/config.toml"),
        "[alias]\nverify = \"check --workspace --all-targets\"\n",
    )
    .expect("minimal .cargo/config.toml should write");
    let git_init_status = std::process::Command::new("git")
        .arg("init")
        .arg("-q")
        .current_dir(temporary_repository.path())
        .status()
        .expect("git init should run");
    assert!(git_init_status.success());

    let fallback_was_called = AtomicBool::new(false);
    let citations_exit = dispatch_xtask_command(
        vec![
            "--repository-root".to_owned(),
            temporary_repository.path().display().to_string(),
            "check-cargo-citations".to_owned(),
        ],
        || {
            fallback_was_called.store(true, Ordering::SeqCst);
            PathBuf::from("/unreachable/fallback")
        },
    );
    assert_eq!(citations_exit, ExitCode::SUCCESS);
    assert!(
        !fallback_was_called.load(Ordering::SeqCst),
        "explicit --repository-root must bypass fallback workspace discovery"
    );

    let installer_help_exit = dispatch_xtask_command(
        vec![
            "--repository-root".to_owned(),
            temporary_repository.path().display().to_string(),
            "install-verification-tools".to_owned(),
            "--help".to_owned(),
        ],
        || {
            fallback_was_called.store(true, Ordering::SeqCst);
            PathBuf::from("/unreachable/fallback")
        },
    );
    assert_eq!(installer_help_exit, ExitCode::SUCCESS);
    assert!(!fallback_was_called.load(Ordering::SeqCst));
}

#[test]
fn should_not_resolve_repository_root_for_standalone_or_unknown_commands() {
    let fallback_was_called = AtomicBool::new(false);
    let empty_exit = dispatch_xtask_command(Vec::new(), || {
        fallback_was_called.store(true, Ordering::SeqCst);
        PathBuf::from("/unreachable")
    });
    assert_eq!(empty_exit, ExitCode::from(2));
    assert!(!fallback_was_called.load(Ordering::SeqCst));

    let unknown_exit = dispatch_xtask_command(vec!["not-a-real-subcommand".to_owned()], || {
        fallback_was_called.store(true, Ordering::SeqCst);
        PathBuf::from("/unreachable")
    });
    assert_eq!(unknown_exit, ExitCode::from(2));
    assert!(!fallback_was_called.load(Ordering::SeqCst));

    let standalone_exit = dispatch_xtask_command(
        vec![
            "commit-identity".to_owned(),
            "--unsupported-flag".to_owned(),
        ],
        || {
            fallback_was_called.store(true, Ordering::SeqCst);
            PathBuf::from("/unreachable")
        },
    );
    assert_eq!(standalone_exit, ExitCode::FAILURE);
    assert!(
        !fallback_was_called.load(Ordering::SeqCst),
        "standalone commands must not require a workspace root"
    );
}
