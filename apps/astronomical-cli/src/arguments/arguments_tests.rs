//! Unit tests for `crate::arguments`: command-line parsing. The per-verb
//! grammar lives in the child modules; this root holds the shared parse
//! entry point and the global-flag behavior.

mod decide_tests;
mod embed_tests;
mod launch_tests;
mod models_tests;
mod quantize_tests;
mod respond_tests;
mod validate_config_tests;

use std::ffi::OsString;

use crate::arguments::{
    CliCommand, LaunchArguments, UsageError, help_text, is_verbose_requested, parse_command,
};

fn process_arguments(arguments: &[&str]) -> Vec<OsString> {
    let mut process_arguments = vec![OsString::from("astronomical")];
    for argument in arguments {
        process_arguments.push(OsString::from(argument));
    }
    process_arguments
}

/// Parses arguments as the CLI would see them after the binary name.
fn parse(arguments: &[&str]) -> Result<CliCommand, UsageError> {
    let process_arguments =
        std::iter::once(OsString::from("astronomical")).chain(arguments.iter().map(OsString::from));
    parse_command(process_arguments)
}

#[test]
fn should_scope_verbose_help_and_version_flags_around_the_harness_separator() {
    assert!(is_verbose_requested(&process_arguments(&["-v", "launch"])));
    assert!(is_verbose_requested(&process_arguments(&[
        "launch",
        "--verbose"
    ])));
    assert!(is_verbose_requested(&process_arguments(&[
        "launch", "-v", "claude", "--", "-v"
    ])));
    assert!(!is_verbose_requested(&process_arguments(&[
        "launch",
        "claude",
        "--",
        "-p",
        "hi",
        "--verbose"
    ])));
    assert!(!is_verbose_requested(&process_arguments(&[])));
    assert!(!is_verbose_requested(&[]));

    for verbose_launch in [
        &["--verbose", "launch", "opencode"][..],
        &["launch", "-v", "opencode"],
    ] {
        assert_eq!(
            parse(verbose_launch).expect("launcher verbose flag is stripped"),
            CliCommand::Launch(LaunchArguments {
                tool_slug: Some("opencode".to_owned()),
                model_id: None,
                harness_arguments: Vec::new(),
            })
        );
    }

    assert_eq!(
        parse(&["launch", "-v", "claude", "--", "--help", "--version", "-v"])
            .expect("flags after -- pass through to the harness"),
        CliCommand::Launch(LaunchArguments {
            tool_slug: Some("claude".to_owned()),
            model_id: None,
            harness_arguments: vec!["--help".into(), "--version".into(), "-v".into()],
        })
    );

    for help_invocation in [
        &["--help"][..],
        &["launch", "-h"],
        &["launch", "--help", "--", "-p"],
    ] {
        assert_eq!(parse(help_invocation), Ok(CliCommand::Help));
    }
    assert_eq!(parse(&["--version"]), Ok(CliCommand::Version));
}

#[test]
fn should_parse_bare_verbs_and_require_a_command_when_invoked_empty() {
    assert_eq!(parse(&["status"]), Ok(CliCommand::Status));
    assert_eq!(parse(&[]), Err(UsageError::MissingCommand));
}

#[test]
fn should_document_launch_targets_and_decision_split_rules_in_help_text() {
    let rendered_help = help_text();

    for expected_line in [
        "       astronomical launch opencode [--model MODEL_ID]",
        "       astronomical launch codex [--model MODEL_ID]",
        "       astronomical launch copilot [--model MODEL_ID]",
        "       astronomical launch pi [--model MODEL_ID]",
        "any number of them",
        "judged better or judged not better",
        "not judged when too few different texts leave none to hold",
    ] {
        assert!(rendered_help.contains(expected_line), "{expected_line}");
    }

    // The numbers the help quotes are the ones the splits use.
    assert!(rendered_help.contains(&format!(
        "calibrate holds texts back from {}, train from {}",
        decision_training::holdout_split::HOLDOUT_EVERY_NTH_STATE,
        decision_training::training_split::HOLD_BACK_STATE_COUNT
    )));
    assert!(!rendered_help.contains("at least 200"));
    assert!(!rendered_help.contains("writes nothing unless"));
}
