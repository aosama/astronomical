//! The `sharing` section was retired with the problem report sender and the
//! daily count. Every Mac that answered one of those questions still has it
//! in config.json, and the document refuses unknown sections, so it must keep
//! loading: an app that will not start after an update is the worst outcome.

use super::*;

fn config_with_sharing(sharing_section: &str) -> String {
    format!(
        r#"{{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{{"model_directories":[]}},"sharing":{sharing_section}}}"#
    )
}

fn load_config(document: &str) -> Result<AstronomicalConfig, config::AstronomicalConfigError> {
    let temporary_home_directory = tempfile::tempdir().expect("temporary home should be created");
    write_config(temporary_home_directory.path(), document);
    AstronomicalConfig::load_from_home_directory(temporary_home_directory.path())
}

#[test]
fn should_still_load_a_config_that_holds_the_retired_sharing_choices() {
    for sharing_section in [
        r#"{"problem_reports":"always","daily_count":true}"#,
        r#"{"problem_reports":"never"}"#,
        r#"{"daily_count":false}"#,
        "{}",
        // Whatever an older or hand-edited file put there is ignored whole.
        r#"{"problem_reports":"sometimes","unknown_choice":3}"#,
        "null",
    ] {
        assert!(
            load_config(&config_with_sharing(sharing_section)).is_ok(),
            "{sharing_section} should load"
        );
    }
}

#[test]
fn should_give_the_same_configuration_with_and_without_the_retired_section() {
    let without_section = load_config(
        r#"{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{"model_directories":[]}}"#,
    )
    .expect("config should load");
    let with_section = load_config(&config_with_sharing(
        r#"{"problem_reports":"always","daily_count":true}"#,
    ))
    .expect("config should load");
    assert_eq!(without_section.generation(), with_section.generation());
}

#[test]
fn should_still_refuse_a_section_that_was_never_part_of_the_document() {
    let unknown_section_document = r#"{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{"model_directories":[]},"telemetry":{}}"#;
    assert!(load_config(unknown_section_document).is_err());
}

#[test]
fn should_offer_no_sharing_setting_in_the_schema() {
    let schema_document: serde_json::Value =
        serde_json::from_slice(config::config_schema_bytes()).expect("schema should be JSON");
    assert!(schema_document["properties"]["sharing"].is_null());
    assert!(schema_document["$defs"]["sharing"].is_null());
}
