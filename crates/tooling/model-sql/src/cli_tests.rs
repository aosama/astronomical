use std::path::PathBuf;

use crate::cli::{ModelSqlCommand, OutputFormat, parse_arguments};

fn args(values: &[&str]) -> Vec<String> {
    values.iter().map(|entry| (*entry).to_owned()).collect()
}

#[test]
fn should_parse_describe_command_with_default_and_json_formats() {
    let default_cmd = parse_arguments(&args(&["describe", "--model", "/models/qwen4"]))
        .expect("describe should parse");
    assert_eq!(
        default_cmd,
        ModelSqlCommand::Describe {
            model_directory: PathBuf::from("/models/qwen4"),
            format: OutputFormat::HumanReadable,
        }
    );

    let json_cmd = parse_arguments(&args(&[
        "describe",
        "--model",
        "/models/qwen4",
        "--format",
        "json",
    ]))
    .expect("json describe should parse");
    assert_eq!(
        json_cmd,
        ModelSqlCommand::Describe {
            model_directory: PathBuf::from("/models/qwen4"),
            format: OutputFormat::Json,
        }
    );
}

#[test]
fn should_parse_explain_command_with_all_options_and_single_or_ranged_layers() {
    let parsed = parse_arguments(&args(&[
        "explain",
        "--model",
        "/models/qwen4",
        "--prompt",
        "The capital of France is",
        "--top-k",
        "10",
        "--memory-limit-gb",
        "32",
        "--layers",
        "0..3",
        "--logit-lens",
        "--format",
        "json",
    ]))
    .expect("full explain command should parse");
    let ModelSqlCommand::Explain {
        model_directory,
        options,
        format,
    } = parsed
    else {
        panic!("expected explain variant");
    };
    assert_eq!(model_directory, PathBuf::from("/models/qwen4"));
    assert_eq!(options.prompt, "The capital of France is");
    assert_eq!(options.top_k_tokens, 10);
    assert_eq!(options.memory_limit_binary_gb, 32);
    assert_eq!(options.layer_filter_start, Some(0));
    assert_eq!(options.layer_filter_end, Some(3));
    assert!(options.enable_logit_lens);
    assert_eq!(format, OutputFormat::Json);

    let single_layer = parse_arguments(&args(&[
        "explain",
        "--model",
        "/models/qwen4",
        "--prompt",
        "hi",
        "--layers",
        "1",
    ]))
    .expect("single-layer filter should parse");
    let ModelSqlCommand::Explain { options, .. } = single_layer else {
        panic!("expected explain variant");
    };
    assert_eq!(options.layer_filter_start, Some(1));
    assert_eq!(options.layer_filter_end, Some(1));
}

#[test]
fn should_reject_invalid_commands_missing_required_flags_and_inverted_layer_ranges() {
    assert!(parse_arguments(&[]).is_err());
    assert!(parse_arguments(&args(&["unknown"])).is_err());
    assert!(parse_arguments(&args(&["describe"])).is_err());
    assert!(parse_arguments(&args(&["explain", "--model", "/m"])).is_err());
    assert!(
        parse_arguments(&args(&[
            "explain", "--model", "/m", "--prompt", "hi", "--top-k", "0"
        ]))
        .is_err()
    );
    assert!(
        parse_arguments(&args(&[
            "explain", "--model", "/m", "--prompt", "hi", "--layers", "5..2"
        ]))
        .is_err()
    );
    assert!(parse_arguments(&args(&["describe", "--model", "/m", "--format", "xml"])).is_err());
}
