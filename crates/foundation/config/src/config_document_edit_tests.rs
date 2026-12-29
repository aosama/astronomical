use serde_json::json;

use super::{
    config_schema_bytes, read_config_document, reset_config_document, save_config_document,
    validate_config_document,
};
use crate::AstronomicalConfigError;

fn valid_document() -> serde_json::Value {
    json!({
        "$schema": "./astronomical-config.schema.json",
        "schema_version": 1,
        "runtime": { "model_directories": [] },
        "chunking": { "experimental_neural_engine_prefill_enabled": true }
    })
}

fn state_directory_with(config_body: &str) -> tempfile::TempDir {
    let state_directory = tempfile::tempdir().expect("a scratch directory");
    std::fs::write(state_directory.path().join("config.json"), config_body)
        .expect("the config is written");
    state_directory
}

fn current_digest(state_directory: &tempfile::TempDir) -> Option<String> {
    read_config_document(state_directory.path())
        .expect("the document reads")
        .document_digest
}

fn permitted_example(schema_node: &serde_json::Value) -> Option<serde_json::Value> {
    if let Some(enum_values) = schema_node["enum"].as_array() {
        return enum_values.first().cloned();
    }
    if schema_node["anyOf"].is_array() {
        return Some(serde_json::Value::Null);
    }
    match schema_node["type"].as_str() {
        Some("boolean") => Some(json!(false)),
        Some("integer") | Some("number") => Some(
            schema_node["minimum"]
                .as_i64()
                .map_or(json!(1), serde_json::Value::from),
        ),
        Some("string") => Some(json!("/absolute/fictional/path")),
        Some("array") => Some(json!([])),
        _ => None,
    }
}

fn schema_definition<'schema>(
    schema: &'schema serde_json::Value,
    reference: &serde_json::Value,
) -> &'schema serde_json::Value {
    let definition_name = reference["$ref"]
        .as_str()
        .expect("the section is a reference")
        .trim_start_matches("#/$defs/");
    &schema["$defs"][definition_name]
}

fn every_setting_set(
    schema: &serde_json::Value,
    definition: &serde_json::Value,
) -> serde_json::Map<String, serde_json::Value> {
    let mut configured_settings = serde_json::Map::new();
    let properties = definition["properties"]
        .as_object()
        .expect("the section has properties");
    for (setting_name, setting_node) in properties {
        if setting_node["$ref"].is_string() {
            let nested = schema_definition(schema, setting_node);
            configured_settings.insert(
                setting_name.clone(),
                serde_json::Value::Object(every_setting_set(schema, nested)),
            );
        } else if let Some(example) = permitted_example(setting_node) {
            configured_settings.insert(setting_name.clone(), example);
        }
    }
    configured_settings
}

#[test]
fn should_read_valid_absent_or_unreadable_config_documents_and_save_validated_edits() {
    let absent_directory = tempfile::tempdir().expect("scratch directory");
    let absent_snapshot = read_config_document(absent_directory.path()).expect("absent read ok");
    assert_eq!(absent_snapshot.document, None);
    assert_eq!(absent_snapshot.document_digest, None);
    assert!(!absent_directory.path().join("config.json").exists());

    let unreadable_directory = state_directory_with("{ not json");
    let unreadable_snapshot =
        read_config_document(unreadable_directory.path()).expect("corrupt read ok");
    assert_eq!(unreadable_snapshot.document, None);
    assert!(unreadable_snapshot.read_error.is_some());
    assert!(unreadable_snapshot.document_digest.is_some());

    let state_directory = state_directory_with(&valid_document().to_string());
    let initial_snapshot = read_config_document(state_directory.path()).expect("valid read ok");
    assert_eq!(initial_snapshot.document, Some(valid_document()));
    assert_eq!(initial_snapshot.read_error, None);
    let initial_digest = initial_snapshot
        .document_digest
        .expect("valid document has digest");
    assert_eq!(initial_digest.len(), 64);

    let mut edited_document = valid_document();
    edited_document["runtime"]["maximum_mlx_memory_gb"] = json!(35);
    let saved_digest = save_config_document(
        state_directory.path(),
        Some(&initial_digest),
        &edited_document,
    )
    .expect("edited document saves");

    let reloaded_snapshot = read_config_document(state_directory.path()).expect("reloaded read ok");
    assert_eq!(reloaded_snapshot.document, Some(edited_document));
    assert_eq!(
        reloaded_snapshot.document_digest.as_deref(),
        Some(saved_digest.as_str())
    );
    assert!(
        state_directory
            .path()
            .join("astronomical-config.schema.json")
            .exists()
    );
}

#[test]
fn should_refuse_stale_digests_unknown_fields_relative_paths_and_out_of_range_values() {
    let stale_directory = state_directory_with(&valid_document().to_string());
    let stale_digest = current_digest(&stale_directory);
    let hand_edited_body = valid_document().to_string() + "\n";
    std::fs::write(
        stale_directory.path().join("config.json"),
        &hand_edited_body,
    )
    .expect("hand edit writes");
    assert!(matches!(
        save_config_document(
            stale_directory.path(),
            stale_digest.as_deref(),
            &valid_document()
        ),
        Err(AstronomicalConfigError::ConfigChangedDuringUpdate)
    ));
    assert_eq!(
        std::fs::read_to_string(stale_directory.path().join("config.json")).expect("reads"),
        hand_edited_body
    );

    let original_body = valid_document().to_string();
    let unknown_field_dir = state_directory_with(&original_body);
    let expected_digest = current_digest(&unknown_field_dir);
    let mut unknown_field_doc = valid_document();
    unknown_field_doc["runtime"]["no_such_setting"] = json!(true);
    assert!(matches!(
        save_config_document(
            unknown_field_dir.path(),
            expected_digest.as_deref(),
            &unknown_field_doc
        ),
        Err(AstronomicalConfigError::ParseConfigFile { .. })
    ));
    assert_eq!(
        std::fs::read_to_string(unknown_field_dir.path().join("config.json")).expect("reads"),
        original_body
    );

    let validation_dir = tempfile::tempdir().expect("validation scratch directory");
    let mut relative_path_doc = valid_document();
    relative_path_doc["runtime"]["model_directories"] = json!(["relative/path"]);
    assert!(matches!(
        validate_config_document(validation_dir.path(), &relative_path_doc),
        Err(AstronomicalConfigError::PathMustBeAbsolute { .. })
    ));

    let mut range_edge_doc = valid_document();
    range_edge_doc["diagnostics"] = json!({ "retained_log_files": 0 });
    assert!(validate_config_document(validation_dir.path(), &range_edge_doc).is_err());
    range_edge_doc["diagnostics"] = json!({ "retained_log_files": 1 });
    assert!(validate_config_document(validation_dir.path(), &range_edge_doc).is_ok());
}

#[test]
fn should_reset_valid_or_corrupt_documents_to_defaults_and_refuse_stale_resets() {
    let original_body = valid_document().to_string();
    let state_directory = state_directory_with(&original_body);
    let expected_digest = current_digest(&state_directory);
    reset_config_document(state_directory.path(), expected_digest.as_deref())
        .expect("valid document resets");
    let reset_snapshot = read_config_document(state_directory.path()).expect("reset reads");
    let reset_document = reset_snapshot.document.expect("reset document parses");
    assert_eq!(reset_document["runtime"]["model_directories"], json!([]));
    assert_eq!(
        reset_document["chunking"]["experimental_neural_engine_prefill_enabled"],
        serde_json::Value::Null
    );
    assert_eq!(
        std::fs::read_to_string(state_directory.path().join("config.previous.json"))
            .expect("previous backup exists"),
        original_body
    );

    let corrupt_directory = state_directory_with("{ not json");
    let corrupt_digest = current_digest(&corrupt_directory);
    reset_config_document(corrupt_directory.path(), corrupt_digest.as_deref())
        .expect("corrupt document resets");
    let recovered_snapshot =
        read_config_document(corrupt_directory.path()).expect("recovered reads");
    assert!(recovered_snapshot.document.is_some());
    assert_eq!(recovered_snapshot.read_error, None);

    let changed_directory = state_directory_with(&valid_document().to_string());
    let stale_digest = current_digest(&changed_directory);
    std::fs::write(changed_directory.path().join("config.json"), "{}\n").expect("hand edit");
    assert!(matches!(
        reset_config_document(changed_directory.path(), stale_digest.as_deref()),
        Err(AstronomicalConfigError::ConfigChangedDuringUpdate)
    ));
    assert!(
        !changed_directory
            .path()
            .join("config.previous.json")
            .exists()
    );
}

#[test]
fn should_keep_bundled_json_schema_defaults_fallbacks_and_all_described_settings_valid() {
    let schema: serde_json::Value =
        serde_json::from_slice(config_schema_bytes()).expect("bundled schema parses");
    assert_eq!(
        schema["$defs"]["chunking"]["properties"]["experimental_neural_engine_prefill_enabled"]["default"],
        json!(false)
    );
    let runtime_properties = &schema["$defs"]["runtime"]["properties"];
    assert_eq!(
        runtime_properties["default_model"]["x-astronomical-builtin-default"],
        crate::BUILTIN_DEFAULT_MODEL_ID
    );
    assert_eq!(
        runtime_properties["neural_engine_program_directory"]["x-astronomical-instance-folder-default"],
        crate::NEURAL_ENGINE_PROGRAM_DIRECTORY_NAME
    );
    assert_eq!(
        runtime_properties["model_download_directory"]["x-astronomical-instance-folder-default"],
        "models"
    );

    let state_directory = tempfile::tempdir().expect("scratch directory");
    let mut full_document = valid_document();
    for section_name in ["runtime", "ssd_prompt_cache", "chunking", "diagnostics"] {
        full_document[section_name] = serde_json::Value::Object(every_setting_set(
            &schema,
            schema_definition(&schema, &schema["properties"][section_name]),
        ));
    }
    full_document["models"] = json!({
        "some-model": serde_json::Value::Object(every_setting_set(&schema, &schema["$defs"]["model"]))
    });
    assert!(validate_config_document(state_directory.path(), &full_document).is_ok());
}
