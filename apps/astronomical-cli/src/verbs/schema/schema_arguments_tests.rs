//! Unit tests for `crate::verbs::schema` argument parsing: the `schema object` grammar —
//! property kinds, modifiers, dotted paths, and the rejection rules.

use std::ffi::OsString;

use crate::arguments::{CliCommand, UsageError, parse_command};
use crate::verbs::schema::{SchemaArguments, SchemaPropertyKind};

fn parse(arguments: &[&str]) -> Result<CliCommand, UsageError> {
    let process_arguments =
        std::iter::once(OsString::from("astronomical")).chain(arguments.iter().map(OsString::from));
    parse_command(process_arguments)
}

fn parsed_schema(arguments: &[&str]) -> SchemaArguments {
    let mut full_arguments = vec!["schema"];
    full_arguments.extend_from_slice(arguments);
    match parse(&full_arguments) {
        Ok(CliCommand::Schema(schema_arguments)) => schema_arguments,
        unexpected_command => panic!("expected schema command, got {unexpected_command:?}"),
    }
}

fn os_arguments(argument_texts: &[&str]) -> Vec<OsString> {
    argument_texts.iter().map(OsString::from).collect()
}

#[test]
fn should_recognize_property_kind_flags_and_json_type_mappings() {
    assert_eq!(SchemaPropertyKind::Double.json_type_name(), "number");

    for property_kind in [
        SchemaPropertyKind::String,
        SchemaPropertyKind::Integer,
        SchemaPropertyKind::Double,
        SchemaPropertyKind::Boolean,
    ] {
        assert_eq!(
            SchemaPropertyKind::from_kind_flag(property_kind.kind_flag()),
            Some(property_kind)
        );
    }
    assert_eq!(SchemaPropertyKind::from_kind_flag("--number"), None);
    assert_eq!(SchemaPropertyKind::from_kind_flag("string"), None);
}

#[test]
fn should_parse_schema_objects_with_every_property_kind() {
    let all_kinds_schema = parsed_schema(&[
        "object",
        "--name",
        "Everything",
        "--string",
        "text",
        "--int",
        "count",
        "--double",
        "ratio",
        "--boolean",
        "enabled",
    ]);
    assert_eq!(all_kinds_schema.object_name, "Everything");
    let parsed_kinds: Vec<SchemaPropertyKind> = all_kinds_schema
        .properties
        .iter()
        .map(|property| property.kind)
        .collect();
    assert_eq!(
        parsed_kinds,
        vec![
            SchemaPropertyKind::String,
            SchemaPropertyKind::Integer,
            SchemaPropertyKind::Double,
            SchemaPropertyKind::Boolean,
        ]
    );
    assert_eq!(all_kinds_schema.properties[0].dotted_path, "text");
    assert_eq!(all_kinds_schema.properties[1].dotted_path, "count");
}

#[test]
fn should_scope_array_optional_and_description_modifiers_to_preceding_property() {
    let modified_schema = parsed_schema(&[
        "object",
        "--name",
        "Tags",
        "--string",
        "label",
        "--array",
        "--optional",
        "--description",
        "Optional tag names",
        "--int",
        "weight",
        "--int",
        "act_count",
        "--description",
        "Acts in the play",
    ]);
    assert_eq!(modified_schema.properties.len(), 3);
    assert!(modified_schema.properties[0].is_array);
    assert!(modified_schema.properties[0].is_optional);
    assert_eq!(
        modified_schema.properties[0].description.as_deref(),
        Some("Optional tag names")
    );
    assert!(!modified_schema.properties[1].is_array);
    assert!(!modified_schema.properties[1].is_optional);
    assert_eq!(modified_schema.properties[1].description, None);
    assert_eq!(
        modified_schema.properties[2].description.as_deref(),
        Some("Acts in the play")
    );
}

#[test]
fn should_reject_invalid_schema_nouns_missing_required_parts_and_conflicting_paths() {
    for (invalid_command, expected_error_substring) in [
        (&["schema", "property"][..], "object"),
        (&["schema", "object", "--string", "name"], "--name"),
        (&["schema", "object", "--name", "Empty"], "property"),
        (
            &["schema", "object", "--name", "Broken", "--array"],
            "--array",
        ),
        (
            &[
                "schema", "object", "--name", "Dupes", "--string", "name", "--int", "name",
            ],
            "name",
        ),
        (
            &[
                "schema", "object", "--name", "Weird", "--string", "name", "--long",
            ],
            "--long",
        ),
        (
            &[
                "schema",
                "object",
                "--name",
                "Clash",
                "--string",
                "address",
                "--string",
                "address.street",
            ],
            "address",
        ),
    ] {
        let usage_error = parse(invalid_command).expect_err("invalid schema invocation must fail");
        assert!(
            usage_error.to_string().contains(expected_error_substring),
            "{usage_error}"
        );
    }

    assert_eq!(
        super::parse_schema_arguments(&os_arguments(&["--name", "Play", "--string", "--array"])),
        Err(UsageError::MissingValue("--string"))
    );
    assert_eq!(
        super::parse_schema_arguments(&os_arguments(&[
            "--name",
            "Play",
            "--string",
            "title",
            "--description",
        ])),
        Err(UsageError::MissingValue("--description"))
    );
    assert_eq!(
        super::parse_schema_arguments(&os_arguments(&["--name", "Play", "--name", "Sonnet"])),
        Err(UsageError::RepeatedArgument("--name"))
    );
}
