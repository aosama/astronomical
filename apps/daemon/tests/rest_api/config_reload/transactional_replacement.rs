//! End-to-end reload coverage for transactional worker replacement failures.

use super::*;
use crate::rest_api::http_exchange_fixtures::read_json_body;
use crate::support::daemon::fixture_worker_executable_path;

#[tokio::test]
async fn should_reject_mismatched_candidate_without_changing_effective_serving_state() {
    let initial_worker_executable_path =
        fixture_worker_executable_path("astronomical-daemon-idle-worker");
    let replacement_worker_executable_path =
        fixture_worker_executable_path("astronomical-daemon-replacement-ready-worker");
    let (config_home_directory, performance_log_directory) =
        create_config_home_with_performance_logs(r#"{"ssd_prompt_cache":{"maximum_size_gb":49}}"#);
    let mut initial_config = sample_resolved_config();
    initial_config.logging_config = config::LoggingConfig::new(
        config_home_directory.join(".astronomical-dev/logs"),
        config::LogLevel::Warn,
        7,
    );
    let initial_generation = initial_config.configuration_generation.clone();
    let worker_handle = launch_configured_fixture_worker(
        &initial_worker_executable_path,
        &performance_log_directory,
        &initial_config,
    )
    .await;
    wait_for_worker_configuration_generation(&worker_handle, Some(&initial_generation)).await;
    let runtime_config_resolver = ResolvedRuntimeConfigResolver::for_development_home_directory(
        config_home_directory.clone(),
        replacement_worker_executable_path,
    );
    let reloadable_config = Arc::new(RwLock::new(initial_config));
    let application = build_application_with_full_control(
        worker_handle.clone(),
        Arc::clone(&reloadable_config),
        runtime_config_resolver,
        ShutdownController::new(),
    );

    let reload_response = post_config_reload(&application).await;
    let reload_status = reload_response.status();
    let reload_document = read_json_body(reload_response, 8 * 1024).await;

    assert_eq!(reload_status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_ne!(
        reload_document["candidate_generation"],
        reload_document["effective_generation"]
    );
    assert_eq!(reload_document["effective_generation"], initial_generation);
    let retained_health = worker_handle.worker_health_snapshot();
    assert_eq!(retained_health.status, WorkerHealthStatus::Ready);
    assert_eq!(
        retained_health
            .worker_runtime_feature_configuration
            .as_ref()
            .map(|configuration| configuration.configuration_generation.as_str()),
        Some(initial_generation.as_str())
    );
    assert_eq!(
        reloadable_config
            .read()
            .expect("live config should remain readable")
            .configuration_generation,
        initial_generation
    );
    worker_handle
        .shutdown()
        .await
        .expect("worker should shut down");
}
