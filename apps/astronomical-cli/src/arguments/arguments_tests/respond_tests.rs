//! Parsing of the `respond` verb: positional or `--text` prompt, repeatable
//! `--image` flags, the generation controls, and the `--schema` file flag.

use std::path::PathBuf;

use crate::arguments::{CliCommand, UsageError};
use crate::verbs::respond::RespondArguments;

use super::parse;

#[test]
fn should_parse_respond_positional_and_text_prompts_with_optional_controls() {
    assert_eq!(
        parse(&["respond", "Hello there"]).expect("a bare respond prompt should parse"),
        CliCommand::Respond(RespondArguments::for_prompt("Hello there"))
    );
    assert_eq!(
        parse(&["respond", "--text", "Hello there"]).expect("--text should parse as the prompt"),
        CliCommand::Respond(RespondArguments::for_prompt("Hello there"))
    );
    assert_eq!(
        parse(&["respond", "--image", "a.png", "Hello there", "--no-stream"])
            .expect("--image before the prompt should parse"),
        CliCommand::Respond(RespondArguments {
            images: vec![PathBuf::from("a.png")],
            no_stream: true,
            ..RespondArguments::for_prompt("Hello there")
        })
    );

    let full_command = parse(&[
        "respond",
        "--text",
        "Describe this",
        "--image",
        "snapshot.png",
        "--image",
        "photo.jpg",
        "--model",
        "test/model",
        "--instructions",
        "Answer in one word",
        "--thinking-budget",
        "512",
        "--schema",
        "answer-schema.json",
        "--no-stream",
    ])
    .expect("respond with every control flag should parse");
    assert_eq!(
        full_command,
        CliCommand::Respond(RespondArguments {
            prompt: "Describe this".to_owned(),
            images: vec![PathBuf::from("snapshot.png"), PathBuf::from("photo.jpg")],
            model_id: Some("test/model".to_owned()),
            instructions: Some("Answer in one word".to_owned()),
            thinking_budget: Some(512),
            schema_path: Some(PathBuf::from("answer-schema.json")),
            no_stream: true,
        })
    );
}

#[test]
fn should_accept_inclusive_thinking_budget_boundaries() {
    for (budget_text, expected_budget) in [("0", 0_u16), ("65535", 65_535)] {
        assert_eq!(
            parse(&["respond", "Hello there", "--thinking-budget", budget_text])
                .expect("boundary thinking budget should parse"),
            CliCommand::Respond(RespondArguments {
                thinking_budget: Some(expected_budget),
                ..RespondArguments::for_prompt("Hello there")
            })
        );
    }
}

#[test]
fn should_reject_missing_conflicting_repeated_or_unknown_respond_arguments() {
    assert!(matches!(
        parse(&["respond"]),
        Err(UsageError::RespondPromptRequired)
    ));
    for conflicting_arguments in [
        &["respond", "Hello there", "--text", "Other"][..],
        &["respond", "One", "Two"],
    ] {
        assert!(matches!(
            parse(conflicting_arguments),
            Err(UsageError::RespondPromptConflict)
        ));
    }

    assert!(matches!(
        parse(&["respond", "--text", "One", "--text", "Two"]),
        Err(UsageError::RepeatedArgument("--text"))
    ));
    assert!(matches!(
        parse(&["respond", "--schema", "a.json", "--schema", "b.json"]),
        Err(UsageError::RepeatedArgument("--schema"))
    ));
    assert!(matches!(
        parse(&["respond", "Hi", "--bogus"]),
        Err(UsageError::UnknownArgument(unknown_flag)) if unknown_flag == "--bogus"
    ));
}

#[test]
fn should_reject_missing_flag_values_and_out_of_range_thinking_budgets() {
    for (arguments_without_value, expected_flag) in [
        (&["respond", "Hello", "--image"][..], "--image"),
        (&["respond", "Hello", "--image", "--no-stream"], "--image"),
        (&["respond", "--text"], "--text"),
        (
            &["respond", "Hello there", "--instructions"],
            "--instructions",
        ),
        (
            &["respond", "Hello there", "--thinking-budget"],
            "--thinking-budget",
        ),
    ] {
        assert!(matches!(
            parse(arguments_without_value),
            Err(UsageError::MissingValue(missing_flag)) if missing_flag == expected_flag
        ));
    }

    for invalid_budget_text in ["lots", "70000"] {
        assert!(matches!(
            parse(&["respond", "Hello there", "--thinking-budget", invalid_budget_text]),
            Err(UsageError::InvalidThinkingBudget(rejected_budget))
                if rejected_budget == invalid_budget_text
        ));
    }
}
