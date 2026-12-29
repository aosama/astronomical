//! Parsing of the `quantize` verb: the `plan`, `convert`, and `evaluate`
//! sub-grammars, parameter validation, and unknown-target rejection. These are
//! pure in-memory parse assertions; the filesystem-driven `plan` and `inspect`
//! journeys live in `tests/integration/quantize.rs`.

use std::path::PathBuf;

use crate::arguments::{CliCommand, UsageError};
use crate::verbs::quantize::{QuantizeCommand, QuantizeMethodArgument};

use super::parse;

#[test]
fn should_parse_quantize_plan_and_convert_invocations() {
    let CliCommand::Quantize(QuantizeCommand::Plan(plan_arguments)) = parse(&[
        "quantize",
        "plan",
        "--sensitivity",
        "sweep.json",
        "--target-bits-per-weight",
        "4.5",
        "--candidate-bits",
        "2,4,8",
        "--json",
    ])
    .expect("the plan invocation should parse") else {
        panic!("expected a plan command");
    };
    assert_eq!(plan_arguments.target_bits_per_weight, 4.5);
    assert_eq!(plan_arguments.candidate_bits, Some(vec![2, 4, 8]));
    assert!(plan_arguments.render_json);

    let CliCommand::Quantize(QuantizeCommand::Convert(convert_arguments)) = parse(&[
        "quantize", "convert", "source", "--output", "out", "--method", "static",
    ])
    .expect("the convert invocation should parse") else {
        panic!("expected a convert command");
    };
    assert_eq!(convert_arguments.source_directory, PathBuf::from("source"));
    assert_eq!(convert_arguments.output_directory, PathBuf::from("out"));
    assert_eq!(convert_arguments.method, QuantizeMethodArgument::Static);
    assert_eq!(convert_arguments.candidate_bits, vec![4, 8]);
    assert_eq!(convert_arguments.group_size, 64);
    assert_eq!(convert_arguments.calibration_sequence_count, 24);
    assert!(convert_arguments.range_search_enabled);
    assert!(!convert_arguments.overwrite_output);
}

#[test]
fn should_parse_quantize_evaluate_defaults_and_explicit_overrides() {
    let CliCommand::Quantize(QuantizeCommand::Evaluate(default_evaluate)) =
        parse(&["quantize", "evaluate", "artifact", "--reference", "base"])
            .expect("default evaluate invocation should parse")
    else {
        panic!("expected an evaluate command");
    };
    assert_eq!(
        default_evaluate.artifact_directory,
        PathBuf::from("artifact")
    );
    assert_eq!(default_evaluate.reference_directory, PathBuf::from("base"));
    assert_eq!(default_evaluate.prompt_count, 64);
    assert_eq!(default_evaluate.sequence_length_tokens, 256);
    assert!(!default_evaluate.render_json);

    let CliCommand::Quantize(QuantizeCommand::Evaluate(explicit_evaluate)) = parse(&[
        "quantize",
        "evaluate",
        "artifact",
        "--reference",
        "base",
        "--prompts",
        "8",
        "--sequence-length",
        "128",
        "--json",
    ])
    .expect("explicit evaluate invocation should parse") else {
        panic!("expected an evaluate command");
    };
    assert_eq!(explicit_evaluate.prompt_count, 8);
    assert_eq!(explicit_evaluate.sequence_length_tokens, 128);
    assert!(explicit_evaluate.render_json);
}

#[test]
fn should_reject_missing_or_unknown_quantize_targets_and_missing_or_repeated_flags() {
    assert!(matches!(
        parse(&["quantize"]),
        Err(UsageError::MissingCommand)
    ));
    assert!(matches!(
        parse(&["quantize", "shrink"]),
        Err(UsageError::UnknownQuantizeTarget(target)) if target == "shrink"
    ));

    assert!(matches!(
        parse(&["quantize", "convert", "source"]),
        Err(UsageError::MissingValue("--output"))
    ));
    assert!(matches!(
        parse(&["quantize", "evaluate", "artifact"]),
        Err(UsageError::MissingValue("--reference"))
    ));

    assert!(matches!(
        parse(&[
            "quantize", "convert", "source", "--output", "a", "--output", "b"
        ]),
        Err(UsageError::RepeatedArgument("--output"))
    ));
    assert!(matches!(
        parse(&[
            "quantize",
            "evaluate",
            "artifact",
            "--reference",
            "base",
            "--reference",
            "other"
        ]),
        Err(UsageError::RepeatedArgument("--reference"))
    ));
}

#[test]
fn should_reject_out_of_range_or_unsupported_quantize_numeric_parameters() {
    for (invalid_arguments, expected_flag) in [
        (
            &[
                "quantize",
                "plan",
                "--sensitivity",
                "sweep.json",
                "--target-bits-per-weight",
                "4.5",
                "--candidate-bits",
                "4,7",
            ][..],
            "--candidate-bits",
        ),
        (
            &[
                "quantize",
                "plan",
                "--sensitivity",
                "sweep.json",
                "--target-bits-per-weight",
                "0",
            ],
            "--target-bits-per-weight",
        ),
        (
            &[
                "quantize",
                "evaluate",
                "artifact",
                "--reference",
                "base",
                "--prompts",
                "0",
            ],
            "--prompts",
        ),
    ] {
        assert!(matches!(
            parse(invalid_arguments),
            Err(UsageError::InvalidQuantizeValue { flag, .. }) if flag == expected_flag
        ));
    }
}
