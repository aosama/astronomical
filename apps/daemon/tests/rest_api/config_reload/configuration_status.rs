use crate::rest_api::http_exchange_fixtures::get_response;
use std::collections::HashMap;

use astronomical_daemon::{RuntimeModelGenerationDefaults, RuntimeModelPolicy};
use ipc_protocol::{
    WorkerAutoregressiveModelConfiguration, WorkerChunkingConfiguration, WorkerModelConfiguration,
    WorkerRuntimeFeatureConfiguration,
};

use super::*;

#[tokio::test]
async fn should_expose_configured_and_worker_effective_generation_with_path_free_model_summary() {
    let configured_generation = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let effective_generation = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let mut resolved_config = sample_resolved_config();
    resolved_config.configuration_generation = configured_generation.to_owned();
    resolved_config.unmatched_model_config_ids = vec!["fictional/dormant-model".to_owned()];
    resolved_config.model_discovery_diagnostics =
        vec![config::ModelDiscoveryDiagnostic::ambiguous_model_identity(
            "ambiguous-model",
            vec![1, 3],
        )];
    let configured_worker_model_configuration = worker_model_configuration();
    let effective_worker_model_configuration = worker_model_configuration();
    resolved_config.model_policy_catalog =
        configured_policy_catalog(configured_worker_model_configuration);
    let mut executor = ScriptedExecutor::ready(Vec::new());
    executor
        .health_snapshot
        .worker_runtime_feature_configuration = Some(WorkerRuntimeFeatureConfiguration {
        configuration_generation: effective_generation.to_owned(),
        astro_ssd_prompt_cache_enabled: true,
        astro_ssd_prompt_cache_maximum_size_bytes: 50_000_000_000,
        loaded_model: Some(effective_worker_model_configuration.runtime_configuration()),
    });
    let temporary_home = tempfile::tempdir().expect("status config home should exist");
    let application = build_development_application_with_reload(
        executor,
        Arc::new(RwLock::new(resolved_config)),
        temporary_home.path().to_path_buf(),
    );

    let status_response = get_response(&application, "/v1/status").await;
    let status_bytes = to_bytes(status_response.into_body(), 64 * 1024)
        .await
        .expect("status response should be readable");
    let status_document: serde_json::Value =
        serde_json::from_slice(&status_bytes).expect("status should contain JSON");

    assert_eq!(
        status_document["configured_generation"],
        configured_generation
    );
    assert_eq!(
        status_document["effective_generation"],
        effective_generation
    );
    assert_eq!(status_document["configuration"]["restart_required"], true);
    assert_eq!(
        status_document["configuration"]["unmatched_model_config_ids"],
        serde_json::json!(["fictional/dormant-model"])
    );
    assert_eq!(
        status_document["configuration"]["model_discovery_diagnostics"],
        serde_json::json!([{
            "code": "ambiguous_model_identity",
            "model_id": "ambiguous-model",
            "configured_root_numbers": [1, 3]
        }])
    );
    assert!(!String::from_utf8_lossy(&status_bytes).contains("/fictional/private"));
    assert_ready_model_summary_separates_configured_from_default_values(&status_document);
    let status_text = String::from_utf8(status_bytes.to_vec()).expect("status should be UTF-8");
    assert!(!status_text.contains("/fictional/private"));
    assert!(!status_text.contains("astro-ssd-prompt-cache"));
}

#[tokio::test]
async fn should_expose_unavailable_model_directory_diagnostics_without_paths() {
    let mut resolved_config = sample_resolved_config();
    resolved_config.model_discovery_diagnostics =
        vec![config::ModelDiscoveryDiagnostic::unavailable_model_directory(4)];
    let temporary_home = tempfile::tempdir().expect("status config home should exist");
    let application = build_development_application_with_reload(
        ScriptedExecutor::ready(Vec::new()),
        Arc::new(RwLock::new(resolved_config)),
        temporary_home.path().to_path_buf(),
    );

    let status_response = get_response(&application, "/v1/status").await;
    let status_bytes = to_bytes(status_response.into_body(), 64 * 1024)
        .await
        .expect("status response should be readable");
    let status_document: serde_json::Value =
        serde_json::from_slice(&status_bytes).expect("status should contain JSON");

    assert_eq!(
        status_document["configuration"]["model_discovery_diagnostics"],
        serde_json::json!([{
            "code": "unavailable_model_directory",
            "model_id": "",
            "configured_root_numbers": [4]
        }])
    );
    assert!(
        !String::from_utf8_lossy(&status_bytes)
            .contains(temporary_home.path().to_string_lossy().as_ref())
    );
}

/// The policy catalog of a daemon whose one model has a configured
/// temperature, top-p, context limit and fixed prompt processing chunk size,
/// stored under a directory the status page must never reveal.
fn configured_policy_catalog(
    configured_worker_model_configuration: WorkerModelConfiguration,
) -> Arc<HashMap<String, RuntimeModelPolicy>> {
    Arc::new(HashMap::from([(
        crate::support::MODEL_ID.to_owned(),
        RuntimeModelPolicy {
            model_directory: PathBuf::from("/fictional/private/target"),
            generation_defaults: RuntimeModelGenerationDefaults {
                maximum_output_tokens: Some(1_024),
                temperature_thousandths: Some(700),
                top_p_thousandths: Some(900),
                repetition_penalty_thousandths: None,
            },
            configured_maximum_context_tokens: Some(16_384),
            default_maximum_context_tokens: 32_768,
            configured_chunking_fields: config::ConfiguredChunkingFields {
                prompt_processing_chunk_size_tokens: true,
                ..Default::default()
            },
            worker_model_configuration: configured_worker_model_configuration,
        },
    )]))
}

fn assert_ready_model_summary_separates_configured_from_default_values(
    status_document: &serde_json::Value,
) {
    assert_eq!(
        status_document["configuration"]["ready_model"]["maximum_output_default_tokens"]["configured"],
        1_024
    );
    assert!(
        status_document["configuration"]["ready_model"]["maximum_output_default_tokens"]["default"]
            .is_null()
    );
    assert_eq!(
        status_document["configuration"]["ready_model"]["maximum_output_default_tokens"]["effective"],
        1_024
    );
    assert_eq!(
        status_document["configuration"]["ready_model"]["temperature"]["configured"],
        0.7
    );
    assert_eq!(
        status_document["configuration"]["ready_model"]["chunking"]["prompt_processing_chunk_size_tokens"]
            ["configured"],
        2_048
    );
    assert!(
        status_document["configuration"]["ready_model"]["chunking"]
            ["full_attention_key_value_growth_tokens"]["configured"]
            .is_null()
    );
    assert_eq!(
        status_document["configuration"]["ready_model"]["chunking"]["ssd_prompt_cache_block_tokens"]
            ["is_configured"],
        false
    );
}

fn worker_model_configuration() -> WorkerModelConfiguration {
    WorkerModelConfiguration::Autoregressive(WorkerAutoregressiveModelConfiguration {
        model_id: crate::support::MODEL_ID.to_owned(),
        maximum_context_tokens: 16_384,
        maximum_output_tokens: 4_096,
        chunking: WorkerChunkingConfiguration {
            prompt_processing_chunk_size_tokens: Some(2_048),
            fixed_ssd_streaming_prompt_processing_chunk_size_tokens: 256,
            full_attention_key_value_growth_tokens: 256,
            prefill_graph_submission_layer_interval: 0,
            experimental_ssd_paging_generation_graph_submission_layer_interval: 0,
            ssd_prompt_cache_block_tokens: Some(128),
            ssd_prompt_cache_common_prefix_stride_blocks: 4,
            experimental_in_memory_prefix_adoption_enabled: false,
            experimental_neural_engine_prefill_enabled: false,
            neural_engine_prefill_mode: None,
            multi_token_prediction_draft_tokens: None,
            kv_cache_format: None,
        },
    })
}
