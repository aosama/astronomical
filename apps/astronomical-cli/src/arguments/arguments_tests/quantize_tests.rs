//! Parsing of the `quantize` verb (`quantize drafter`), parameter validation,
//! and unknown-target rejection.

use std::path::PathBuf;

use crate::arguments::{CliCommand, UsageError};
use crate::verbs::quantize::QuantizeCommand;

use super::parse;

#[test]
fn should_parse_quantize_drafter_invocation() {
    let CliCommand::Quantize(QuantizeCommand::Drafter(drafter_arguments)) = parse(&[
        "quantize",
        "drafter",
        "source-drafter",
        "--output",
        "packed",
    ])
    .expect("the drafter invocation should parse") else {
        panic!("expected a drafter command");
    };
    assert_eq!(
        drafter_arguments.drafter_directory,
        PathBuf::from("source-drafter")
    );
    assert_eq!(drafter_arguments.output_directory, PathBuf::from("packed"));

    // Flag-before-positional ordering is accepted as well.
    let CliCommand::Quantize(QuantizeCommand::Drafter(reordered_arguments)) = parse(&[
        "quantize",
        "drafter",
        "--output",
        "packed",
        "source-drafter",
    ])
    .expect("flag-first drafter invocation should parse") else {
        panic!("expected a drafter command");
    };
    assert_eq!(reordered_arguments, drafter_arguments);
}

#[test]
fn should_reject_missing_or_unknown_quantize_targets_and_invalid_drafter_flags() {
    assert!(matches!(
        parse(&["quantize"]),
        Err(UsageError::MissingCommand)
    ));
    for retired_or_unknown_target in ["plan", "inspect", "convert", "evaluate", "shrink"] {
        assert!(
            matches!(
                parse(&["quantize", retired_or_unknown_target]),
                Err(UsageError::UnknownQuantizeTarget(target)) if target == retired_or_unknown_target
            ),
            "target `{retired_or_unknown_target}` must be rejected"
        );
    }

    assert!(matches!(
        parse(&["quantize", "drafter", "--output", "packed"]),
        Err(UsageError::MissingValue("DRAFTER_DIR"))
    ));
    assert!(matches!(
        parse(&["quantize", "drafter", "source-drafter"]),
        Err(UsageError::MissingValue("--output"))
    ));
    assert!(matches!(
        parse(&["quantize", "drafter", "source-drafter", "--output"]),
        Err(UsageError::MissingValue("--output"))
    ));
    assert!(matches!(
        parse(&[
            "quantize",
            "drafter",
            "source-drafter",
            "--output",
            "a",
            "--output",
            "b",
        ]),
        Err(UsageError::RepeatedArgument("--output"))
    ));
    assert!(matches!(
        parse(&[
            "quantize",
            "drafter",
            "source-drafter",
            "extra-dir",
            "--output",
            "packed",
        ]),
        Err(UsageError::UnknownArgument(argument)) if argument == "extra-dir"
    ));
}
