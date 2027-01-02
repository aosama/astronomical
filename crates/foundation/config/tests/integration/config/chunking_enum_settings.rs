use super::{AstronomicalConfig, AstronomicalConfigError, write_config};

fn assert_chunking_enum_setting_defaults_merges_and_validates(
    field_key: &str,
    expected_default: &str,
    global_override: &str,
    model_override: &str,
    invalid_value: &str,
    expected_error_field: &'static str,
    extract_value: fn(&config::ChunkingConfig) -> &str,
) {
    let default_home = tempfile::tempdir().expect("temp home");
    write_config(default_home.path(), r#"{}"#);
    let default_loaded =
        AstronomicalConfig::load_from_home_directory(default_home.path()).expect("default loads");
    assert_eq!(
        extract_value(&default_loaded.chunking().expect("chunking")),
        expected_default
    );

    let override_home = tempfile::tempdir().expect("temp home");
    write_config(
        override_home.path(),
        &format!(
            r#"{{
              "$schema": "./astronomical-config.schema.json",
              "schema_version": 1,
              "runtime": {{ "model_directories": [] }},
              "chunking": {{ "{field_key}": "{global_override}" }},
              "models": {{
                "override-model": {{ "chunking": {{ "{field_key}": "{model_override}" }} }}
              }}
            }}"#
        ),
    );
    let override_loaded =
        AstronomicalConfig::load_from_home_directory(override_home.path()).expect("override loads");
    assert_eq!(
        extract_value(&override_loaded.chunking().expect("global")),
        global_override
    );
    assert_eq!(
        extract_value(
            override_loaded
                .resolved_model_config("override-model", 262_144)
                .expect("model")
                .chunking()
        ),
        model_override
    );

    let invalid_home = tempfile::tempdir().expect("temp home");
    write_config(
        invalid_home.path(),
        &format!(r#"{{ "chunking": {{ "{field_key}": "{invalid_value}" }} }}"#),
    );
    assert!(matches!(
        AstronomicalConfig::load_from_home_directory(invalid_home.path()),
        Err(AstronomicalConfigError::InvalidChunkingValue {
            field_name,
            ..
        }) if field_name == expected_error_field
    ));
}

#[test]
fn should_accept_and_ignore_retired_kv_cache_format_in_chunking_config() {
    for legacy_value in [
        r#""auto""#,
        r#""unquantized""#,
        r#""int8""#,
        r#""k8v5""#,
        r#""kv4""#,
        "null",
    ] {
        let home = tempfile::tempdir().expect("temp home");
        write_config(
            home.path(),
            &format!(
                r#"{{
                  "$schema": "./astronomical-config.schema.json",
                  "schema_version": 1,
                  "runtime": {{ "model_directories": [] }},
                  "chunking": {{ "kv_cache_format": {legacy_value} }},
                  "models": {{
                    "override-model": {{ "chunking": {{ "kv_cache_format": {legacy_value} }} }}
                  }}
                }}"#
            ),
        );
        let loaded = AstronomicalConfig::load_from_home_directory(home.path())
            .expect("retired kv_cache_format should parse cleanly");
        assert!(loaded.chunking().is_ok());
        assert!(
            loaded
                .resolved_model_config("override-model", 262_144)
                .is_ok()
        );
    }
}

#[test]
fn should_default_merge_and_validate_neural_engine_prefill_mode_in_chunking_config() {
    assert_chunking_enum_setting_defaults_merges_and_validates(
        "neural_engine_prefill_mode",
        "on",
        "off",
        "on",
        "turbo_mode",
        "chunking.neural_engine_prefill_mode",
        config::ChunkingConfig::neural_engine_prefill_mode,
    );
}

#[test]
fn should_normalize_legacy_neural_engine_prefill_modes_to_on() {
    for legacy_mode in ["thermal_offload", "concurrent_overlap"] {
        let home = tempfile::tempdir().expect("temp home");
        write_config(
            home.path(),
            &format!(r#"{{ "chunking": {{ "neural_engine_prefill_mode": "{legacy_mode}" }} }}"#),
        );
        let loaded =
            AstronomicalConfig::load_from_home_directory(home.path()).expect("legacy mode loads");
        assert_eq!(
            loaded
                .chunking()
                .expect("chunking")
                .neural_engine_prefill_mode(),
            "on",
            "legacy mode {legacy_mode} should upgrade cleanly to \"on\""
        );
    }
}
