//! Acceptance coverage for strict v1 model policy and inheritance.

use super::*;

#[test]
fn should_resolve_full_v1_model_configuration_over_global_chunking() {
    let temporary_home_directory = tempfile::tempdir().expect("temporary home should be created");
    write_config(
        temporary_home_directory.path(),
        r#"{
          "$schema":"./astronomical-config.schema.json",
          "schema_version":1,
          "runtime":{"model_directories":[],"maximum_mlx_memory_gb":16},
          "ssd_prompt_cache":{"enabled":false,"maximum_size_gb":20},
          "chunking":{"prompt_processing_chunk_size_tokens":2048,"full_attention_key_value_growth_tokens":256},
          "models":{"organization/target":{"limits":{"maximum_context_tokens":32768},"generation_defaults":{"temperature":0.7,"top_p":0.9,"maximum_output_tokens":4096},"chunking":{"prompt_processing_chunk_size_tokens":4096}}},
          "diagnostics":{"performance_attribution_enabled":true,"log_level":"debug","retained_log_files":3}
        }"#,
    );

    let astronomical_config =
        AstronomicalConfig::load_from_home_directory(temporary_home_directory.path())
            .expect("full v1 config should load");
    let model_config = astronomical_config
        .resolved_model_config("organization/target", 65_536)
        .expect("model policy should resolve");

    assert_eq!(model_config.maximum_context_tokens(), Some(32_768));
    assert_eq!(model_config.maximum_output_tokens(), 4_096);
    assert_eq!(model_config.temperature(), Some(0.7));
    assert_eq!(model_config.top_p(), Some(0.9));
    assert_eq!(
        model_config
            .chunking()
            .prompt_processing_chunk_size_tokens(),
        Some(4_096)
    );
    assert_eq!(
        model_config
            .chunking()
            .full_attention_key_value_growth_tokens(),
        256
    );
    assert_eq!(
        astronomical_config
            .maximum_mlx_memory_bytes()
            .expect("memory ceiling should resolve"),
        Some(17_179_869_184)
    );
    assert!(!astronomical_config.astro_ssd_prompt_cache_enabled());
    assert_eq!(
        astronomical_config
            .astro_ssd_prompt_cache()
            .expect("astro SSD prompt cache should resolve")
            .global_astro_ssd_prompt_cache_maximum_size_bytes(),
        21_474_836_480
    );
    assert!(astronomical_config.performance_attribution_enabled());
    assert_eq!(
        astronomical_config
            .logging()
            .expect("diagnostics should resolve")
            .level(),
        LogLevel::Debug
    );
}

#[test]
fn should_inherit_model_defaults_when_model_entry_or_properties_are_omitted() {
    let temporary_home_directory = tempfile::tempdir().expect("temporary home should be created");
    write_config(
        temporary_home_directory.path(),
        r#"{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{"model_directories":[]},"chunking":{"prompt_processing_chunk_size_tokens":6144,"ssd_prompt_cache_block_tokens":1024},"models":{"target":{"chunking":{"full_attention_key_value_growth_tokens":512,"ssd_prompt_cache_block_tokens":null}}}}"#,
    );
    let astronomical_config =
        AstronomicalConfig::load_from_home_directory(temporary_home_directory.path())
            .expect("partial model config should load");

    let configured_model = astronomical_config
        .resolved_model_config("target", 65_536)
        .expect("partial model policy should resolve");
    let unconfigured_model = astronomical_config
        .resolved_model_config("another", 65_536)
        .expect("automatic model policy should resolve");

    assert_eq!(configured_model.maximum_output_tokens(), 20_480);
    assert_eq!(configured_model.temperature(), None);
    assert_eq!(configured_model.top_p(), None);
    assert_eq!(
        configured_model
            .chunking()
            .prompt_processing_chunk_size_tokens(),
        Some(6_144)
    );
    assert_eq!(
        configured_model
            .chunking()
            .full_attention_key_value_growth_tokens(),
        512
    );
    assert_eq!(
        configured_model.chunking().ssd_prompt_cache_block_tokens(),
        None
    );
    assert_eq!(
        unconfigured_model
            .chunking()
            .ssd_prompt_cache_block_tokens(),
        Some(1_024)
    );
    assert_eq!(unconfigured_model.maximum_output_tokens(), 20_480);
}

#[test]
fn should_clamp_the_internal_output_default_for_a_small_context() {
    let temporary_home_directory = tempfile::tempdir().expect("temporary home should be created");
    write_config(
        temporary_home_directory.path(),
        r#"{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{"model_directories":[]}}"#,
    );
    let astronomical_config =
        AstronomicalConfig::load_from_home_directory(temporary_home_directory.path())
            .expect("minimal config should load");

    let model_config = astronomical_config
        .resolved_model_config("small-model", 2_048)
        .expect("the internal default should leave prompt room on small-context models");

    assert_eq!(model_config.maximum_output_tokens(), 512);
    assert!(!model_config.has_explicit_maximum_output_tokens());

    let ane_model_config = astronomical_config
        .resolved_model_config("ane-8k-model", 8_192)
        .expect("an 8k model should default to a quarter-context reply budget");
    assert_eq!(ane_model_config.maximum_output_tokens(), 2_048);
}

#[test]
fn should_apply_a_context_ceiling_not_exceeding_the_discovered_artifact() {
    let temporary_home_directory = tempfile::tempdir().expect("temporary home should be created");
    write_config(
        temporary_home_directory.path(),
        r#"{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{"model_directories":[]},"models":{"target":{"limits":{"maximum_context_tokens":32768}}}}"#,
    );
    let astronomical_config =
        AstronomicalConfig::load_from_home_directory(temporary_home_directory.path())
            .expect("config should load");

    assert_eq!(
        astronomical_config
            .resolved_model_config("target", 32_768)
            .expect("equal context ceilings should be valid")
            .maximum_context_tokens(),
        Some(32_768)
    );
    assert!(matches!(
        astronomical_config.resolved_model_config("target", 16_384),
        Err(AstronomicalConfigError::ConfiguredContextExceedsArtifact { .. })
    ));
}

#[test]
fn should_reject_an_explicit_output_default_that_does_not_fit_effective_context() {
    let temporary_home_directory = tempfile::tempdir().expect("temporary home should be created");
    write_config(
        temporary_home_directory.path(),
        r#"{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{"model_directories":[]},"models":{"target":{"limits":{"maximum_context_tokens":2048},"generation_defaults":{"maximum_output_tokens":2048}}}}"#,
    );
    let astronomical_config =
        AstronomicalConfig::load_from_home_directory(temporary_home_directory.path())
            .expect("the structurally valid config should load before artifact resolution");

    assert!(matches!(
        astronomical_config.resolved_model_config("target", 65_536),
        Err(AstronomicalConfigError::ConfiguredOutputNotSmallerThanContext { .. })
    ));
}

#[test]
fn should_reject_invalid_model_ranges_and_unknown_nested_fields() {
    for invalid_model_config in [
        r#"{"generation_defaults":{"temperature":2.1}}"#,
        r#"{"generation_defaults":{"temperature":0.0001}}"#,
        r#"{"generation_defaults":{"top_p":1.1}}"#,
        r#"{"generation_defaults":{"top_p":0.0001}}"#,
        r#"{"generation_defaults":{"repetition_penalty":0.9}}"#,
        r#"{"generation_defaults":{"repetition_penalty":2.1}}"#,
        r#"{"generation_defaults":{"repetition_penalty":1.0001}}"#,
        r#"{"generation_defaults":{"maximum_output_tokens":0}}"#,
        r#"{"generation_defaults":{"maximum_output_tokens":65536}}"#,
        r#"{"limits":{"maximum_context_tokens":0}}"#,
        r#"{"limits":{"maximum_context_tokens":1}}"#,
        r#"{"unknown":1}"#,
        r#"{"acceleration":{"unknown":1}}"#,
        r#"{"generation_defaults":{"unknown":1}}"#,
    ] {
        let temporary_home_directory =
            tempfile::tempdir().expect("temporary home should be created");
        write_config(
            temporary_home_directory.path(),
            &format!(
                r#"{{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{{"model_directories":[]}},"models":{{"target":{invalid_model_config}}}}}"#
            ),
        );

        AstronomicalConfig::load_from_home_directory(temporary_home_directory.path())
            .expect_err("invalid strict model policy must fail");
    }
}

#[test]
fn should_reject_control_characters_in_model_relationship_identities() {
    let configured_models = serde_json::json!({"target\nmodel": {}});
    let temporary_home_directory = tempfile::tempdir().expect("temporary home should be created");
    write_config(
        temporary_home_directory.path(),
        &serde_json::json!({
            "$schema": "./astronomical-config.schema.json",
            "schema_version": 1,
            "runtime": {"model_directories": []},
            "models": configured_models,
        })
        .to_string(),
    );

    AstronomicalConfig::load_from_home_directory(temporary_home_directory.path())
        .expect_err("model relationship identities must reject control characters");
}

#[test]
fn should_reject_duplicate_keys_at_every_object_depth() {
    for duplicate_document in [
        r#"{"schema_version":1,"schema_version":1,"runtime":{"model_directories":[]}}"#,
        r#"{"schema_version":1,"runtime":{"model_directories":[],"model_directories":[]}}"#,
        r#"{"schema_version":1,"runtime":{"model_directories":[]},"models":{"target":{},"target":{}}}"#,
        r#"{"schema_version":1,"runtime":{"model_directories":[]},"models":{"target":{"limits":{"maximum_context_tokens":1,"maximum_context_tokens":2}}}}"#,
    ] {
        let temporary_home_directory =
            tempfile::tempdir().expect("temporary home should be created");
        write_config(temporary_home_directory.path(), duplicate_document);

        assert!(matches!(
            AstronomicalConfig::load_from_home_directory(temporary_home_directory.path()),
            Err(AstronomicalConfigError::DuplicateConfigKey { .. })
        ));
    }
}

#[test]
fn should_resolve_the_repetition_penalty_generation_default_with_boundaries() {
    for (configured_repetition_penalty, expected_repetition_penalty) in
        [("1", Some(1.0)), ("1.05", Some(1.05)), ("2", Some(2.0))]
    {
        let temporary_home_directory =
            tempfile::tempdir().expect("temporary home should be created");
        write_config(
            temporary_home_directory.path(),
            &format!(
                r#"{{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{{"model_directories":[]}},"models":{{"target":{{"generation_defaults":{{"repetition_penalty":{configured_repetition_penalty}}}}}}}}}"#
            ),
        );

        let astronomical_config =
            AstronomicalConfig::load_from_home_directory(temporary_home_directory.path())
                .expect("the repetition penalty config should load");
        let model_config = astronomical_config
            .resolved_model_config("target", 65_536)
            .expect("the model policy should resolve");

        assert_eq!(
            model_config.repetition_penalty(),
            expected_repetition_penalty,
            "repetition penalty {configured_repetition_penalty} should resolve"
        );
    }

    let temporary_home_directory = tempfile::tempdir().expect("temporary home should be created");
    write_config(
        temporary_home_directory.path(),
        r#"{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{"model_directories":[]},"models":{"target":{}}}"#,
    );
    let astronomical_config =
        AstronomicalConfig::load_from_home_directory(temporary_home_directory.path())
            .expect("the penalty-free config should load");
    let model_config = astronomical_config
        .resolved_model_config("target", 65_536)
        .expect("the model policy should resolve");
    assert_eq!(
        model_config.repetition_penalty(),
        None,
        "an absent penalty must stay absent so the sampler keeps its neutral identity"
    );
}

#[test]
fn should_ignore_the_speculative_decoding_block_length_at_both_levels() {
    let temporary_home_directory = tempfile::tempdir().expect("temp home should be created");
    write_config(
        temporary_home_directory.path(),
        r#"{
          "$schema":"./astronomical-config.schema.json",
          "schema_version":1,
          "runtime":{"model_directories":[],"maximum_mlx_memory_gb":16},
          "chunking": {
            "speculative_decoding_block_length_tokens": 8,
            "prompt_processing_chunk_size_tokens": 2048
          },
          "models": {
            "organization/target": {
              "chunking": {
                "speculative_decoding_block_length_tokens": 4,
                "prompt_processing_chunk_size_tokens": 4096
              }
            }
          }
        }"#,
    );

    // The key is accepted and ignored at the global level and inside a
    // per-model chunking override alike, while the real override fields
    // still merge. Drafting does not consult the value.
    let astronomical_config = AstronomicalConfig::load_from_home_directory(
        temporary_home_directory.path(),
    )
    .expect("the configuration carrying ignored speculative keys at both levels should load");
    let model_config = astronomical_config
        .resolved_model_config("organization/target", 65_536)
        .expect("the model policy should resolve");

    assert_eq!(
        model_config
            .chunking()
            .prompt_processing_chunk_size_tokens(),
        Some(4096),
        "the per-model chunking override must still win for real fields"
    );
}

/// #1898: the Library and `models download` speak full Hugging Face IDs, so a `models` entry
/// keyed that way must configure the installed model, which the daemon knows by its leaf ID.
#[test]
fn should_apply_a_full_huggingface_id_entry_to_the_installed_leaf_model() {
    let temporary_home_directory = tempfile::tempdir().expect("temporary home should be created");
    write_config(
        temporary_home_directory.path(),
        r#"{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{"model_directories":[]},"models":{"organization/target":{"generation_defaults":{"temperature":0.7}}}}"#,
    );
    let astronomical_config =
        AstronomicalConfig::load_from_home_directory(temporary_home_directory.path())
            .expect("full-ID model entry should load");

    let installed_model = astronomical_config
        .resolved_model_config("target", 65_536)
        .expect("the leaf model should resolve");
    let other_model = astronomical_config
        .resolved_model_config("another", 65_536)
        .expect("an unconfigured model should resolve");

    assert_eq!(installed_model.temperature(), Some(0.7));
    assert_eq!(other_model.temperature(), None);
    assert_eq!(
        astronomical_config.configured_model_id_for("target", None),
        Some("organization/target")
    );
    assert_eq!(
        astronomical_config.configured_model_id_for("another", None),
        None
    );
}

#[test]
fn should_prefer_the_exact_leaf_entry_over_a_full_huggingface_id_entry() {
    let temporary_home_directory = tempfile::tempdir().expect("temporary home should be created");
    write_config(
        temporary_home_directory.path(),
        r#"{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{"model_directories":[]},"models":{"organization/target":{"generation_defaults":{"temperature":0.7}},"target":{"generation_defaults":{"temperature":0.2}}}}"#,
    );
    let astronomical_config =
        AstronomicalConfig::load_from_home_directory(temporary_home_directory.path())
            .expect("both entries should load");

    let installed_model = astronomical_config
        .resolved_model_config("target", 65_536)
        .expect("the leaf model should resolve");

    assert_eq!(installed_model.temperature(), Some(0.2));
    assert_eq!(
        astronomical_config.configured_model_id_for("target", None),
        Some("target")
    );
}
