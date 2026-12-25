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

#[test]
fn should_parse_dml_insert_update_and_delete_commands() {
    use crate::cli_dml::DmlCommand;
    use crate::patch::{ConflictResolution, PatchOperation, RelationCardinality};

    let insert = parse_arguments(&args(&[
        "insert",
        "--model",
        "/m",
        "--patch",
        "/p.json",
        "--subject",
        "The capital of France",
        "--relation",
        "is",
        "--value",
        "Lyon",
        "--cardinality",
        "multiset",
        "--on-conflict",
        "update",
        "--target-layer",
        "33",
    ]))
    .expect("insert should parse");
    assert!(matches!(
        insert,
        ModelSqlCommand::Dml(DmlCommand::Mutate {
            cardinality: RelationCardinality::MultisetOneToMany,
            conflict_resolution: ConflictResolution::Update,
            operation: PatchOperation::Insert,
            target_layer: 33,
            ..
        })
    ));
    let update = parse_arguments(&args(&[
        "update",
        "--model",
        "/m",
        "--patch",
        "/p.json",
        "--subject",
        "S",
        "--relation",
        "R",
        "--old-value",
        "Paris",
        "--value",
        "Lyon",
    ]))
    .expect("update should parse");
    assert!(matches!(
        update,
        ModelSqlCommand::Dml(DmlCommand::Mutate {
            operation: PatchOperation::Update { .. },
            ..
        })
    ));
    let delete = parse_arguments(&args(&[
        "delete",
        "--model",
        "/m",
        "--patch",
        "/p.json",
        "--subject",
        "S",
        "--relation",
        "R",
        "--value",
        "Paris",
    ]))
    .expect("delete should parse");
    assert!(matches!(
        delete,
        ModelSqlCommand::Dml(DmlCommand::Mutate {
            operation: PatchOperation::Delete { .. },
            ..
        })
    ));
}

#[test]
fn should_parse_select_and_patch_list_and_reject_invalid_dml_flags() {
    use crate::cli_dml::DmlCommand;
    use crate::patch::ExecutionMode;

    let select = parse_arguments(&args(&[
        "select",
        "--model",
        "/m",
        "--patch",
        "/p.json",
        "--prompt",
        "The capital of France is",
        "--mode",
        "way1",
        "--generate",
        "8",
    ]))
    .expect("select should parse");
    assert!(matches!(
        select,
        ModelSqlCommand::Dml(DmlCommand::Select {
            mode: ExecutionMode::Way1,
            generate_tokens: 8,
            ..
        })
    ));
    assert!(matches!(
        parse_arguments(&args(&["patch-list", "--patch", "/p.json"])).expect("patch-list"),
        ModelSqlCommand::Dml(DmlCommand::PatchList { .. })
    ));
    assert!(
        parse_arguments(&args(&[
            "update",
            "--model",
            "/m",
            "--patch",
            "/p.json",
            "--subject",
            "S",
            "--relation",
            "R",
            "--value",
            "V",
        ]))
        .is_err()
    );
    assert!(
        parse_arguments(&args(&[
            "select", "--model", "/m", "--prompt", "hi", "--mode", "bogus",
        ]))
        .is_err()
    );
}

#[test]
fn should_parse_unified_knowledge_pack_kinds_and_chat_framing() {
    use crate::cli_dml::DmlCommand;
    use crate::dml::PromptFraming;
    use crate::patch::{ExecutionMode, KnowledgeEntryKind, PatchOperation, RelationCardinality};

    let rule = parse_arguments(&args(&[
        "insert",
        "--model",
        "/m",
        "--patch",
        "/p.json",
        "--kind",
        "rule",
        "--subject",
        "A brother of your father",
        "--relation",
        "is your",
        "--value",
        "uncle",
    ]))
    .expect("rule kind should parse");
    assert!(matches!(
        rule,
        ModelSqlCommand::Dml(DmlCommand::Mutate {
            entry_kind: Some(KnowledgeEntryKind::Rule),
            cardinality: RelationCardinality::MultisetOneToMany,
            ..
        })
    ));

    let retract = parse_arguments(&args(&[
        "insert",
        "--model",
        "/m",
        "--patch",
        "/p.json",
        "--kind",
        "retract",
        "--subject",
        "The capital of France",
        "--relation",
        "is",
        "--value",
        "Paris",
    ]))
    .expect("retract kind should parse");
    assert!(matches!(
        retract,
        ModelSqlCommand::Dml(DmlCommand::Mutate {
            entry_kind: Some(KnowledgeEntryKind::Retraction),
            operation: PatchOperation::Delete { .. },
            ..
        })
    ));

    let chat_select = parse_arguments(&args(&[
        "select",
        "--model",
        "/m",
        "--prompt",
        "who is the king of zotopia?",
        "--chat",
    ]))
    .expect("default unified chat select should parse");
    assert!(matches!(
        chat_select,
        ModelSqlCommand::Dml(DmlCommand::Select {
            mode: ExecutionMode::Unified,
            framing: PromptFraming::ConversationalChat,
            ..
        })
    ));
}

#[test]
fn should_parse_verify_cli_command_and_flags() {
    use crate::cli_dml::DmlCommand;

    let verify = parse_arguments(&args(&[
        "verify",
        "--model",
        "/m",
        "--patch",
        "/p.json",
        "--record-id",
        "2",
        "--format",
        "json",
    ]))
    .expect("verify should parse");
    assert!(matches!(
        verify,
        ModelSqlCommand::Dml(DmlCommand::Verify {
            format: OutputFormat::Json,
            ..
        })
    ));
}
