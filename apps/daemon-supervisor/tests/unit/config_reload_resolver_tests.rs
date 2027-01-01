//! Config-file and model-root resolution coverage used by the reload journey.

use std::fs;
use std::path::{Path, PathBuf};

use daemon_supervisor::{
    ConfigReloadDecision, ConfigReloadDiff, ResolvedRuntimeConfigError,
    ResolvedRuntimeConfigResolver,
};

#[test]
fn should_resolve_reload_config_from_the_config_file() {
    let config_home_directory = tempfile::tempdir()
        .expect("a config home should be created")
        .keep();
    let config_file_path = config_home_directory
        .join(".astronomical-dev")
        .join("config.json");
    std::fs::create_dir_all(
        config_file_path
            .parent()
            .expect("the config path should have a parent"),
    )
    .expect("the config directory should be created");
    std::fs::write(
        &config_file_path,
        r#"{
            "$schema": "./astronomical-config.schema.json",
            "schema_version": 1,
            "runtime": {
                "model_directories": []
            },
            "chunking": {
                "prompt_processing_chunk_size_tokens": 4096,
                "full_attention_key_value_growth_tokens": 192,
                "prefill_graph_submission_layer_interval": 0,
                "experimental_ssd_paging_generation_graph_submission_layer_interval": 6,
                "ssd_prompt_cache_block_tokens": 768,
                "ssd_prompt_cache_common_prefix_stride_blocks": 8
            },
            "ssd_prompt_cache": {
                "maximum_size_gb": 1
            }
        }"#,
    )
    .expect("the config file should be written");
    let resolver = ResolvedRuntimeConfigResolver::for_development_home_directory(
        config_home_directory.clone(),
        PathBuf::from("/fallback/worker"),
    );

    let resolved_config = resolver.load().expect("the reload config should resolve");

    assert_eq!(resolved_config.bind_address, "127.0.0.1:6733");
    assert_eq!(
        resolved_config.worker_executable_path,
        PathBuf::from("/fallback/worker")
    );
    assert_eq!(
        resolved_config
            .astro_ssd_prompt_cache_config
            .global_astro_ssd_prompt_cache_root_directory(),
        &config_home_directory.join(".astronomical-dev/cache")
    );
}

/// #1898: a `models` entry keyed by the full Hugging Face ID, as the Library names the model,
/// configures the installed model that the daemon knows by its leaf ID, and only an entry that
/// configures nothing is reported as unmatched.
#[test]
fn should_apply_a_full_huggingface_id_entry_and_report_only_entries_that_match_nothing() {
    let config_home_directory = tempfile::tempdir().expect("a config home should be created");
    write_minimal_qwen_model(
        &config_home_directory
            .path()
            .join(".astronomical-dev/models/astronomical-test/example-qwen"),
    );
    write_development_config_with_models(
        config_home_directory.path(),
        &[],
        &serde_json::json!({
            "astronomical-test/example-qwen": {"generation_defaults": {"temperature": 0.7}},
            "astronomical-test/not-installed": {"generation_defaults": {"temperature": 0.1}},
        }),
    );

    let resolved_config = development_resolver(config_home_directory.path())
        .load()
        .expect("the config should resolve");

    assert_eq!(
        resolved_config.model_policy_catalog["example-qwen"]
            .generation_defaults
            .temperature_thousandths,
        Some(700)
    );
    assert_eq!(
        resolved_config.unmatched_model_config_ids,
        ["astronomical-test/not-installed"]
    );
}

/// A Library download records its full Hugging Face ID beside the model, so an entry for another
/// organisation's model of the same name must not configure it.
#[test]
fn should_not_apply_another_organisations_entry_to_a_library_model() {
    let config_home_directory = tempfile::tempdir().expect("a config home should be created");
    let model_directory = config_home_directory
        .path()
        .join(".astronomical-dev/models/astronomical-test/example-qwen");
    write_minimal_qwen_model(&model_directory);
    write_library_provenance(&model_directory, "astronomical-test/example-qwen");
    write_development_config_with_models(
        config_home_directory.path(),
        &[],
        &serde_json::json!({
            "other-organisation/example-qwen": {"generation_defaults": {"temperature": 0.7}},
            "astronomical-test/example-qwen": {"generation_defaults": {"temperature": 0.4}},
        }),
    );

    let resolved_config = development_resolver(config_home_directory.path())
        .load()
        .expect("the config should resolve");

    assert_eq!(
        resolved_config.model_policy_catalog["example-qwen"]
            .generation_defaults
            .temperature_thousandths,
        Some(400)
    );
    assert_eq!(
        resolved_config.unmatched_model_config_ids,
        ["other-organisation/example-qwen"]
    );
}

#[test]
fn should_report_an_entry_shadowed_by_an_exact_entry_as_unmatched() {
    let config_home_directory = tempfile::tempdir().expect("a config home should be created");
    write_minimal_qwen_model(
        &config_home_directory
            .path()
            .join(".astronomical-dev/models/astronomical-test/example-qwen"),
    );
    write_development_config_with_models(
        config_home_directory.path(),
        &[],
        &serde_json::json!({
            "astronomical-test/example-qwen": {"generation_defaults": {"temperature": 0.7}},
            "example-qwen": {"generation_defaults": {"temperature": 0.2}},
        }),
    );

    let resolved_config = development_resolver(config_home_directory.path())
        .load()
        .expect("the config should resolve");

    assert_eq!(
        resolved_config.model_policy_catalog["example-qwen"]
            .generation_defaults
            .temperature_thousandths,
        Some(200)
    );
    assert_eq!(
        resolved_config.unmatched_model_config_ids,
        ["astronomical-test/example-qwen"]
    );
}

#[test]
fn should_treat_a_missing_automatic_models_directory_as_an_empty_library_without_creating_it() {
    let config_home_directory = tempfile::tempdir().expect("a config home should be created");
    write_development_config(config_home_directory.path(), &[]);
    let resolver = development_resolver(config_home_directory.path());
    let automatic_models_directory = resolver.instance_paths().models_directory();

    let resolved_config = resolver
        .load()
        .expect("an absent automatic library should resolve as empty");

    assert!(resolved_config.discovered_models.is_empty());
    assert!(resolved_config.configured_model_directories.is_empty());
    assert!(!automatic_models_directory.exists());
}

#[test]
fn should_discover_the_automatic_organization_model_tree_before_configured_roots() {
    let config_home_directory = tempfile::tempdir().expect("a config home should be created");
    let automatic_models_directory = config_home_directory
        .path()
        .join(".astronomical-dev/models");
    let automatic_model_directory = automatic_models_directory
        .join("astronomical-test")
        .join("example-qwen");
    let configured_models_directory = config_home_directory.path().join("configured-models");
    let configured_model_directory = configured_models_directory
        .join("astronomical-test")
        .join("configured-qwen");
    write_minimal_qwen_model(&automatic_model_directory);
    write_minimal_qwen_model(&configured_model_directory);
    write_development_config(
        config_home_directory.path(),
        std::slice::from_ref(&configured_models_directory),
    );
    let resolver = development_resolver(config_home_directory.path());

    let resolved_config = resolver
        .load()
        .expect("automatic and configured libraries should resolve together");
    let discovered_model_ids = resolved_config
        .discovered_models
        .iter()
        .map(|model| model.model_id.as_str())
        .collect::<Vec<_>>();

    assert_eq!(discovered_model_ids, ["example-qwen", "configured-qwen"]);
    assert!(
        resolved_config
            .discovered_models
            .iter()
            .all(|discovered_model| discovered_model.model_size_bytes > 0)
    );
    assert_eq!(
        resolved_config.configured_model_directories,
        vec![configured_models_directory]
    );
}

#[test]
fn should_scan_a_repeated_automatic_root_once_while_preserving_authored_configuration() {
    let config_home_directory = tempfile::tempdir().expect("a config home should be created");
    let automatic_models_directory = config_home_directory
        .path()
        .join(".astronomical-dev/models");
    write_minimal_qwen_model(
        &automatic_models_directory
            .join("astronomical-test")
            .join("example-qwen"),
    );
    write_development_config(
        config_home_directory.path(),
        std::slice::from_ref(&automatic_models_directory),
    );
    let resolver = development_resolver(config_home_directory.path());

    let resolved_config = resolver
        .load()
        .expect("a repeated lexical root should not duplicate model discovery");

    assert_eq!(resolved_config.discovered_models.len(), 1);
    assert_eq!(
        resolved_config.configured_model_directories,
        vec![automatic_models_directory]
    );
}

#[test]
fn should_keep_unrelated_models_available_and_report_duplicate_authored_identities() {
    let config_home_directory = tempfile::tempdir().expect("a config home should be created");
    let first_models_directory = config_home_directory.path().join("first-models");
    let second_models_directory = config_home_directory.path().join("second-models");
    write_minimal_qwen_model(&first_models_directory.join("ambiguous-model"));
    write_minimal_qwen_model(&second_models_directory.join("ambiguous-model"));
    write_minimal_qwen_model(&second_models_directory.join("available-model"));
    write_development_config(
        config_home_directory.path(),
        &[first_models_directory, second_models_directory],
    );
    let resolver = development_resolver(config_home_directory.path());

    let resolved_config = resolver
        .load()
        .expect("ambiguous authored identities should not prevent startup");
    let discovered_model_ids = resolved_config
        .discovered_models
        .iter()
        .map(|model| model.model_id.as_str())
        .collect::<Vec<_>>();

    assert_eq!(discovered_model_ids, vec!["available-model"]);
    assert_eq!(resolved_config.model_discovery_diagnostics.len(), 1);
    assert_eq!(
        resolved_config.model_discovery_diagnostics[0].code,
        config::ModelDiscoveryDiagnosticCode::AmbiguousModelIdentity
    );
    assert_eq!(
        resolved_config.model_discovery_diagnostics[0].model_id,
        "ambiguous-model"
    );
    assert_eq!(
        resolved_config.model_discovery_diagnostics[0].configured_root_numbers,
        vec![1, 2]
    );
    assert!(
        !format!("{:?}", resolved_config.model_discovery_diagnostics)
            .contains(config_home_directory.path().to_string_lossy().as_ref())
    );

    let corrected_models_directory = resolved_config.configured_model_directories[1].clone();
    write_development_config(
        config_home_directory.path(),
        std::slice::from_ref(&corrected_models_directory),
    );
    let corrected_config = resolver
        .load()
        .expect("removing one duplicate root should restore the model");
    let mut corrected_model_ids = corrected_config
        .discovered_models
        .iter()
        .map(|model| model.model_id.as_str())
        .collect::<Vec<_>>();
    corrected_model_ids.sort_unstable();
    assert!(corrected_config.model_discovery_diagnostics.is_empty());
    assert_eq!(
        corrected_model_ids,
        vec!["ambiguous-model", "available-model"]
    );
}

#[test]
fn should_keep_remaining_models_when_an_authored_root_is_missing() {
    let config_home_directory = tempfile::tempdir().expect("a config home should be created");
    let missing_models_directory = config_home_directory.path().join("deleted-models");
    let available_models_directory = config_home_directory.path().join("available-models");
    write_minimal_qwen_model(&available_models_directory.join("kept-model"));
    write_development_config(
        config_home_directory.path(),
        &[missing_models_directory, available_models_directory],
    );
    let resolver = development_resolver(config_home_directory.path());

    let resolved_config = resolver
        .load()
        .expect("a missing authored root must not prevent startup");

    assert_eq!(resolved_config.discovered_models.len(), 1);
    assert_eq!(resolved_config.discovered_models[0].model_id, "kept-model");
    assert_eq!(resolved_config.model_discovery_diagnostics.len(), 1);
    assert_eq!(
        resolved_config.model_discovery_diagnostics[0].code,
        config::ModelDiscoveryDiagnosticCode::UnavailableModelDirectory
    );
    assert_eq!(
        resolved_config.model_discovery_diagnostics[0].configured_root_numbers,
        vec![1]
    );
    assert!(
        !format!("{:?}", resolved_config.model_discovery_diagnostics)
            .contains(config_home_directory.path().to_string_lossy().as_ref())
    );
}

#[test]
fn should_start_when_the_automatic_models_path_is_not_a_directory() {
    let config_home_directory = tempfile::tempdir().expect("a config home should be created");
    write_development_config(config_home_directory.path(), &[]);
    let resolver = development_resolver(config_home_directory.path());
    let automatic_models_directory = resolver.instance_paths().models_directory();
    fs::write(&automatic_models_directory, b"not a directory")
        .expect("the non-directory fixture should be written");

    let resolved_config = resolver
        .load()
        .expect("a non-directory automatic root must not prevent startup");

    assert!(resolved_config.discovered_models.is_empty());
    assert!(resolved_config.model_discovery_diagnostics.is_empty());
}

#[cfg(unix)]
#[test]
fn should_return_a_typed_error_when_automatic_root_metadata_cannot_be_read() {
    let config_home_directory = tempfile::tempdir().expect("a config home should be created");
    write_development_config(config_home_directory.path(), &[]);
    let resolver = development_resolver(config_home_directory.path());
    let automatic_models_directory = resolver.instance_paths().models_directory();
    std::os::unix::fs::symlink("models", &automatic_models_directory)
        .expect("the automatic-root symlink loop should be created");

    let resolution_error = resolver
        .load()
        .expect_err("automatic-root metadata failure should remain typed");

    assert!(matches!(
        resolution_error,
        ResolvedRuntimeConfigError::AutomaticModelDirectoryMetadata {
            model_directory,
            ..
        } if model_directory == automatic_models_directory
    ));
}

#[test]
fn should_prefer_the_automatic_library_copy_when_the_same_identity_exists_elsewhere() {
    let config_home_directory = tempfile::tempdir().expect("a config home should be created");
    let automatic_models_directory = config_home_directory
        .path()
        .join(".astronomical-dev/models");
    let automatic_model_directory = automatic_models_directory
        .join("astronomical-test")
        .join("shared-qwen");
    let configured_models_directory = config_home_directory.path().join("configured-models");
    let configured_model_directory = configured_models_directory
        .join("another-organization")
        .join("shared-qwen");
    write_minimal_qwen_model(&automatic_model_directory);
    write_minimal_qwen_model(&configured_model_directory);
    write_development_config(
        config_home_directory.path(),
        std::slice::from_ref(&configured_models_directory),
    );
    let resolver = development_resolver(config_home_directory.path());

    let resolved_config = resolver
        .load()
        .expect("a later configured copy should not block the Library copy");

    assert_eq!(resolved_config.discovered_models.len(), 1);
    assert_eq!(
        resolved_config.discovered_models[0].model_directory,
        automatic_model_directory
    );
}

#[test]
fn should_not_replace_the_worker_when_idle_unload_is_saved_at_its_default() {
    // The same home keeps discovery and paths fixed, so only the document
    // digest can move the generation. An explicit 60 must not.
    let home_directory = tempfile::tempdir().expect("temporary home should be created");
    write_idle_unload_seconds(home_directory.path(), None);
    let omitted = development_resolver(home_directory.path())
        .load()
        .expect("an omitted idle span should resolve");
    write_idle_unload_seconds(home_directory.path(), Some(60));
    let explicit_default = development_resolver(home_directory.path())
        .load()
        .expect("an explicit idle default should resolve");

    assert_eq!(omitted.idle_model_unload_seconds, 60);
    assert_eq!(explicit_default.idle_model_unload_seconds, 60);
    assert_eq!(
        omitted.configuration_generation,
        explicit_default.configuration_generation
    );
    match ConfigReloadDiff::compare(&omitted, &explicit_default) {
        ConfigReloadDecision::NoWorkerRestart {
            reloaded_fields, ..
        } => assert!(
            reloaded_fields.is_empty(),
            "saving the default must list no change, got {reloaded_fields:?}"
        ),
        other => panic!("saving idle unload at 60 must keep the worker, got {other:?}"),
    }
}

#[test]
fn should_give_a_new_generation_when_idle_unload_leaves_its_default() {
    let home_directory = tempfile::tempdir().expect("temporary home should be created");
    write_idle_unload_seconds(home_directory.path(), None);
    let omitted = development_resolver(home_directory.path())
        .load()
        .expect("an omitted idle span should resolve");
    write_idle_unload_seconds(home_directory.path(), Some(0));
    let explicit_zero = development_resolver(home_directory.path())
        .load()
        .expect("an explicit zero idle span should resolve");

    assert_eq!(explicit_zero.idle_model_unload_seconds, 0);
    assert_ne!(
        omitted.configuration_generation,
        explicit_zero.configuration_generation
    );
    match ConfigReloadDiff::compare(&omitted, &explicit_zero) {
        ConfigReloadDecision::NoWorkerRestart {
            reloaded_fields, ..
        } => assert_eq!(reloaded_fields, ["idle_model_unload_seconds".to_owned()]),
        other => panic!("leaving the idle default must reload in place, got {other:?}"),
    }
}

fn write_idle_unload_seconds(home_directory: &Path, idle_unload_seconds: Option<u64>) {
    write_development_config(home_directory, &[]);
    let Some(idle_unload_seconds) = idle_unload_seconds else {
        return;
    };
    let config_file_path = home_directory.join(".astronomical-dev").join("config.json");
    let mut config_document: serde_json::Value = serde_json::from_slice(
        &fs::read(&config_file_path).expect("the written config should be readable"),
    )
    .expect("the written config should be JSON");
    config_document["runtime"]["idle_model_unload_seconds"] =
        serde_json::json!(idle_unload_seconds);
    fs::write(
        &config_file_path,
        serde_json::to_vec(&config_document).expect("the idle-unload config should serialize"),
    )
    .expect("the idle-unload config should be written");
}

fn development_resolver(config_home_directory: &Path) -> ResolvedRuntimeConfigResolver {
    ResolvedRuntimeConfigResolver::for_development_home_directory(
        config_home_directory.to_path_buf(),
        PathBuf::from("/fictional/fallback-worker"),
    )
}

fn write_development_config(config_home_directory: &Path, model_directories: &[PathBuf]) {
    write_development_config_with_models(
        config_home_directory,
        model_directories,
        &serde_json::json!({}),
    );
}

fn write_development_config_with_models(
    config_home_directory: &Path,
    model_directories: &[PathBuf],
    models_document: &serde_json::Value,
) {
    let config_file_path = config_home_directory
        .join(".astronomical-dev")
        .join("config.json");
    fs::create_dir_all(
        config_file_path
            .parent()
            .expect("the config path should have a parent"),
    )
    .expect("the config directory should be created");
    let config_document = serde_json::json!({
        "$schema": "./astronomical-config.schema.json",
        "schema_version": 1,
        "runtime": {"model_directories": model_directories},
        "models": models_document,
    });
    fs::write(
        config_file_path,
        serde_json::to_vec(&config_document).expect("the config fixture should serialize"),
    )
    .expect("the config fixture should be written");
}

/// The provenance file a Library download writes beside the model it publishes.
fn write_library_provenance(model_directory: &Path, provider_model_id: &str) {
    let provenance_document = serde_json::json!({
        "provider_model_id": provider_model_id,
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "schema_version": 1,
    });
    fs::write(
        model_directory.join(".astronomical-library-provenance.json"),
        serde_json::to_vec(&provenance_document).expect("the provenance should serialize"),
    )
    .expect("the provenance should be written");
}

fn write_minimal_qwen_model(model_directory: &Path) {
    const MODEL_SHARD_BYTES: &[u8] = b"fictional-shard";
    fs::create_dir_all(model_directory).expect("the model fixture directory should be created");
    fs::write(
        model_directory.join("config.json"),
        r#"{"model_type":"qwen3_5_moe","text_config":{"max_position_embeddings":262144}}"#,
    )
    .expect("the model config should be written");
    fs::write(
        model_directory.join("model-00001.safetensors"),
        MODEL_SHARD_BYTES,
    )
    .expect("the model shard should be written");
    fs::write(
        model_directory.join("model.safetensors.index.json"),
        format!(
            r#"{{"metadata":{{"total_size":{}}},"weight_map":{{"model.embed_tokens.weight":"model-00001.safetensors"}}}}"#,
            MODEL_SHARD_BYTES.len()
        ),
    )
    .expect("the model index should be written");
    fs::write(
        model_directory.join("tokenizer.json"),
        r#"{"version":1,"model":{"type":"BPE"}}"#,
    )
    .expect("the tokenizer fixture should be written");
}
