use super::parse_cargo_metadata_value;

#[test]
fn should_parse_valid_cargo_metadata_json_and_reject_malformed_input() {
    let parsed = parse_cargo_metadata_value(r#"{"packages":[],"workspace_root":"/tmp"}"#)
        .expect("valid JSON should parse");
    assert_eq!(parsed["workspace_root"], "/tmp");

    let error_text = parse_cargo_metadata_value("not json").unwrap_err();
    assert!(error_text.contains("cargo metadata is not valid JSON"));
}
