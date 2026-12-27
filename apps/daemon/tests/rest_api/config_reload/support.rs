use super::*;

pub(super) async fn post_config_reload(application: &axum::Router) -> axum::response::Response {
    application
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/config/reload")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::empty())
                .expect("the reload request should be valid"),
        )
        .await
        .expect("the application should return a reload response")
}

pub(super) fn write_config_file(home_directory: &std::path::Path, config_body: &str) {
    let configured_fields: serde_json::Value =
        serde_json::from_str(config_body).expect("the partial v1 fixture should be valid JSON");
    let mut config_document = serde_json::json!({
        "$schema": "./astronomical-config.schema.json",
        "schema_version": 1,
        "runtime": { "model_directories": [] }
    });
    let configured_fields = configured_fields
        .as_object()
        .expect("the partial v1 fixture should be an object");
    let config_document_fields = config_document
        .as_object_mut()
        .expect("the base v1 fixture should be an object");
    for (field_name, field_value) in configured_fields {
        config_document_fields.insert(field_name.clone(), field_value.clone());
    }
    write_raw_config_file(
        home_directory,
        &serde_json::to_string_pretty(&config_document).expect("the v1 fixture should serialize"),
    );
}

pub(super) fn write_raw_config_file(home_directory: &std::path::Path, config_body: &str) {
    let config_file = home_directory.join(".astronomical-dev").join("config.json");
    std::fs::create_dir_all(config_file.parent().expect("config file has a parent"))
        .expect("the config directory should be created");
    std::fs::write(&config_file, config_body).expect("the config file should be written");
}

pub(super) fn write_minimal_qwen_model(model_directory: &std::path::Path) {
    const MODEL_SHARD_BYTES: &[u8] = b"fictional-shard";
    std::fs::create_dir_all(model_directory).expect("the model directory should be created");
    std::fs::write(
        model_directory.join("config.json"),
        r#"{"model_type":"qwen3_5_moe","text_config":{"max_position_embeddings":262144}}"#,
    )
    .expect("the model config should be written");
    std::fs::write(
        model_directory.join("model-00001.safetensors"),
        MODEL_SHARD_BYTES,
    )
    .expect("the model shard should be written");
    std::fs::write(
        model_directory.join("model.safetensors.index.json"),
        format!(
            r#"{{"metadata":{{"total_size":{}}},"weight_map":{{"model.embed_tokens.weight":"model-00001.safetensors"}}}}"#,
            MODEL_SHARD_BYTES.len()
        ),
    )
    .expect("the model index should be written");
    std::fs::write(
        model_directory.join("tokenizer.json"),
        r#"{"version":1,"model":{"type":"BPE"}}"#,
    )
    .expect("the tokenizer should be written");
}

pub(crate) fn sample_resolved_config() -> ResolvedRuntimeConfig {
    use std::collections::HashMap;
    ResolvedRuntimeConfig {
        neural_engine_program_directory: "neural-engine-programs".into(),
        configuration_generation:
            "1111111111111111111111111111111111111111111111111111111111111111".to_owned(),
        worker_executable_path: PathBuf::from("/tmp/astronomical-inference-worker"),
        discovered_models: Vec::new(),
        model_discovery_diagnostics: Vec::new(),
        configured_model_directories: Vec::new(),
        model_policy_catalog: Arc::new(HashMap::new()),
        unmatched_model_config_ids: Vec::new(),
        maximum_mlx_memory_bytes: None,
        parallel_slots: None,
        astro_ssd_prompt_cache_enabled: true,
        configured_astro_ssd_prompt_cache_enabled: None,
        metal_residency_refresh_enabled: false,
        // These reload tests write config files that omit the span, so the
        // live fixture holds the default the reload will resolve; any other
        // value would make every reload report a span change.
        idle_model_unload_seconds: config::DEFAULT_IDLE_MODEL_UNLOAD_SECONDS,
        menu_bar_shows_progress_and_speed: false,
        menu_bar_shows_technical_details: false,
        // On, as a config file without a skill section resolves, so a reload
        // against this starting point reports no skill change.
        skill_settings: astronomical_daemon::SkillSettings {
            declared_to_models: true,
            updates_from_web: true,
            index_path: Default::default(),
        },
        configured_astro_ssd_prompt_cache_maximum_size_bytes: None,
        performance_attribution_enabled: false,
        astro_ssd_prompt_cache_config: config::AstroSsdPromptCacheConfig::new(
            PathBuf::from("/tmp/astro-ssd-prompt-cache"),
            50_000_000_000,
        ),
        bind_address: "127.0.0.1:6733".to_owned(),
        logging_config: config::LoggingConfig::new(
            PathBuf::from("/tmp/astronomical-logs"),
            config::LogLevel::Warn,
            7,
        ),
    }
}

pub(super) fn sample_resolved_config_in_home(
    config_home_directory: &std::path::Path,
) -> ResolvedRuntimeConfig {
    let mut resolved_config = sample_resolved_config();
    resolved_config.astro_ssd_prompt_cache_config = config::AstroSsdPromptCacheConfig::new(
        config_home_directory
            .join(".astronomical-dev")
            .join("cache"),
        50_000_000_000,
    );
    resolved_config.logging_config = config::LoggingConfig::new(
        config_home_directory.join(".astronomical-dev").join("logs"),
        config::LogLevel::Warn,
        7,
    );
    resolved_config
}

pub(super) fn create_config_home_with_performance_logs(config_body: &str) -> (PathBuf, PathBuf) {
    let config_home_directory = tempfile::tempdir()
        .expect("a config home should be created")
        .keep();
    write_config_file(&config_home_directory, config_body);
    let performance_log_directory = config_home_directory.join("performance");
    std::fs::create_dir_all(&performance_log_directory)
        .expect("the performance log directory should be created");
    (config_home_directory, performance_log_directory)
}

pub(super) async fn launch_configured_fixture_worker(
    worker_executable_path: &std::path::Path,
    performance_log_directory: &std::path::Path,
    initial_config: &ResolvedRuntimeConfig,
) -> WorkerHandle {
    WorkerHandle::launch_with_startup_configuration(
        worker_executable_path,
        Duration::from_secs(2),
        GenerationPerformanceLog::open(performance_log_directory)
            .expect("the performance log should open"),
        Arc::clone(&initial_config.model_policy_catalog),
        initial_config.worker_startup_configuration(),
    )
    .await
    .expect("the fixture worker should launch")
}

pub(super) async fn wait_for_worker_configuration_generation(
    worker_handle: &WorkerHandle,
    expected_generation: Option<&str>,
) {
    let readiness_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let health_snapshot = worker_handle.worker_health_snapshot();
        let configuration_ready = match (
            &health_snapshot.worker_runtime_feature_configuration,
            expected_generation,
        ) {
            (Some(configuration), Some(expected)) => {
                configuration.configuration_generation == expected
            }
            (Some(_), None) => true,
            (None, _) => false,
        };
        if health_snapshot.status == WorkerHealthStatus::Ready && configuration_ready {
            return;
        }
        assert!(
            Instant::now() < readiness_deadline,
            "the fixture worker should acknowledge startup configuration"
        );
        sleep(Duration::from_millis(10)).await;
    }
}

pub(super) async fn post_shutdown(application: &axum::Router) -> axum::response::Response {
    application
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/control/shutdown")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::empty())
                .expect("the shutdown request should be valid"),
        )
        .await
        .expect("the application should return a shutdown response")
}
