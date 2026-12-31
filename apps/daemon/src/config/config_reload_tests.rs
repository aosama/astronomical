//! Pure config-reload diff logic tests.
//!
//! These tests verify the classification of changed config fields into
//! reload, worker-restart, and rest-api-restart categories without
//! starting a worker process or HTTP listener.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use crate::{
    ConfigReloadDecision, ConfigReloadDiff, ResolvedConfigurationGeneration, ResolvedRuntimeConfig,
    RuntimeModelPolicy,
};
use config::{
    AstroSsdPromptCacheConfig, ImageGenerationCapabilities, LogLevel, LoggingConfig,
    ModelCapabilities,
};
use ipc_protocol::{
    WorkerAutoregressiveModelConfiguration, WorkerChunkingConfiguration,
    WorkerImageGenerationModelConfiguration, WorkerModelConfiguration,
};

#[test]
fn should_require_rest_api_restart_for_bind_address_logging_and_performance_attribution_changes() {
    let baseline = sample_resolved_config();

    let mut rebound = sample_resolved_config();
    rebound.bind_address = "127.0.0.1:6734".to_owned();
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &rebound),
        ConfigReloadDecision::RestApiRestartRequired { ref restart_required_fields, .. }
            if restart_required_fields.contains(&"daemon.bind_address".to_owned())
    ));

    let mut relogged = sample_resolved_config();
    relogged.logging_config =
        LoggingConfig::new(PathBuf::from("/tmp/astronomical-logs-b"), LogLevel::Warn, 7);
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &relogged),
        ConfigReloadDecision::RestApiRestartRequired { ref restart_required_fields, .. }
            if restart_required_fields.contains(&"logging".to_owned())
    ));

    let mut attribution_toggled = sample_resolved_config();
    attribution_toggled.performance_attribution_enabled = true;
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &attribution_toggled),
        ConfigReloadDecision::RestApiRestartRequired { ref restart_required_fields, .. }
            if restart_required_fields == &["diagnostics.performance_attribution_enabled".to_owned()]
    ));
}

/// A coding agent keeps a request running almost all the time, and a worker
/// restart must wait for a pause; daemon-filled sampling defaults apply in place.
#[test]
fn should_keep_worker_running_when_config_is_unchanged_or_only_sampling_defaults_change() {
    let baseline = sample_resolved_config();
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &sample_resolved_config()),
        ConfigReloadDecision::NoWorkerRestart { .. }
    ));

    let mut refresh_current = sample_resolved_config();
    refresh_current.metal_residency_refresh_enabled = true;
    let mut refresh_candidate = sample_resolved_config();
    refresh_candidate.metal_residency_refresh_enabled = true;
    assert!(matches!(
        ConfigReloadDiff::compare(&refresh_current, &refresh_candidate),
        ConfigReloadDecision::NoWorkerRestart { .. }
    ));

    let mut temperature_candidate = sample_resolved_config();
    candidate_default_policy(&mut temperature_candidate)
        .generation_defaults
        .temperature_thousandths = Some(100);
    temperature_candidate.configuration_generation = "next-generation".to_owned();
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &temperature_candidate),
        ConfigReloadDecision::NoWorkerRestart { ref reloaded_fields, .. }
            if reloaded_fields == &["model_generation_defaults".to_owned()]
    ));

    let mut penalties_candidate = sample_resolved_config();
    let generation_defaults =
        &mut candidate_default_policy(&mut penalties_candidate).generation_defaults;
    generation_defaults.top_p_thousandths = Some(950);
    generation_defaults.repetition_penalty_thousandths = Some(1_050);
    assert!(!ConfigReloadDiff::compare(&baseline, &penalties_candidate).worker_restart_required());
}

#[test]
fn should_apply_menu_bar_and_idle_unload_settings_live_unless_paired_with_worker_setting() {
    let baseline = sample_resolved_config();

    let mut progress_candidate = sample_resolved_config();
    progress_candidate.menu_bar_shows_progress_and_speed = true;
    progress_candidate.configuration_generation = "next-generation".to_owned();
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &progress_candidate),
        ConfigReloadDecision::NoWorkerRestart { ref reloaded_fields, .. }
            if reloaded_fields == &["menu_bar.show_progress_and_speed".to_owned()]
    ));

    let mut technical_candidate = sample_resolved_config();
    technical_candidate.menu_bar_shows_technical_details = true;
    technical_candidate.configuration_generation = "next-generation".to_owned();
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &technical_candidate),
        ConfigReloadDecision::NoWorkerRestart { ref reloaded_fields, .. }
            if reloaded_fields == &["menu_bar.show_technical_details".to_owned()]
    ));

    let mut unload_enabled = sample_resolved_config();
    unload_enabled.idle_model_unload_seconds = 300;
    unload_enabled.configuration_generation = "next-generation".to_owned();
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &unload_enabled),
        ConfigReloadDecision::NoWorkerRestart { ref reloaded_fields, .. }
            if reloaded_fields == &["idle_model_unload_seconds".to_owned()]
    ));

    let mut unload_was_on = sample_resolved_config();
    unload_was_on.idle_model_unload_seconds = 60;
    assert!(matches!(
        ConfigReloadDiff::compare(&unload_was_on, &baseline),
        ConfigReloadDecision::NoWorkerRestart { ref reloaded_fields, .. }
            if reloaded_fields == &["idle_model_unload_seconds".to_owned()]
    ));

    let mut combined_candidate = sample_resolved_config();
    combined_candidate.idle_model_unload_seconds = 120;
    combined_candidate.metal_residency_refresh_enabled = true;
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &combined_candidate),
        ConfigReloadDecision::RestartWorker { ref reloaded_fields, .. }
            if reloaded_fields.contains(&"idle_model_unload_seconds".to_owned())
                && reloaded_fields.contains(&"metal_residency_refresh_enabled".to_owned())
    ));
}

#[test]
fn should_restart_worker_for_artifact_dormant_policy_and_per_model_policy_changes() {
    let next_generation =
        "2222222222222222222222222222222222222222222222222222222222222222".to_owned();
    let mut with_artifact = sample_resolved_config();
    with_artifact.discovered_models = vec![sample_discovered_model("revision-a")];
    let mut revised_artifact = with_artifact.clone();
    revised_artifact.configuration_generation = next_generation.clone();
    revised_artifact.discovered_models[0].revision = "revision-b".to_owned();
    assert!(matches!(
        ConfigReloadDiff::compare(&with_artifact, &revised_artifact),
        ConfigReloadDecision::RestartWorker { ref reloaded_fields, .. }
            if reloaded_fields == &["discovered_model_artifacts".to_owned()]
    ));

    let baseline = sample_resolved_config();
    let mut dormant_added = baseline.clone();
    dormant_added.configuration_generation = next_generation.clone();
    dormant_added.unmatched_model_config_ids = vec!["temporarily-absent-model".to_owned()];
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &dormant_added),
        ConfigReloadDecision::RestartWorker { ref reloaded_fields, .. }
            if reloaded_fields == &["dormant_model_policies".to_owned()]
    ));

    let mut dormant_edited = dormant_added.clone();
    dormant_edited.configuration_generation = "3".repeat(64);
    assert!(matches!(
        ConfigReloadDiff::compare(&dormant_added, &dormant_edited),
        ConfigReloadDecision::RestartWorker { ref reloaded_fields, .. }
            if reloaded_fields == &["resolved_configuration".to_owned()]
    ));

    let mut chunking_changed = sample_resolved_config();
    candidate_default_policy(&mut chunking_changed)
        .worker_model_configuration
        .autoregressive_mut()
        .expect("sample policy should be autoregressive")
        .chunking
        .prompt_processing_chunk_size_tokens = Some(4_096);
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &chunking_changed),
        ConfigReloadDecision::RestartWorker { ref reloaded_fields, .. }
            if reloaded_fields == &["model_policies".to_owned()]
    ));

    // The worker's model configuration carries its own copy of the output limit.
    let mut output_limit_changed = sample_resolved_config();
    let output_policy = candidate_default_policy(&mut output_limit_changed);
    output_policy.generation_defaults.maximum_output_tokens = Some(8_192);
    output_policy
        .worker_model_configuration
        .autoregressive_mut()
        .expect("sample policy should be autoregressive")
        .maximum_output_tokens = 8_192;
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &output_limit_changed),
        ConfigReloadDecision::RestartWorker { ref reloaded_fields, .. }
            if reloaded_fields.contains(&"model_generation_defaults".to_owned())
                && reloaded_fields.contains(&"model_policies".to_owned())
    ));
}

#[test]
fn should_restart_worker_for_residency_cache_and_directory_changes_and_propagate_startup_flag() {
    let baseline = sample_resolved_config();

    let mut refresh_on = sample_resolved_config();
    refresh_on.metal_residency_refresh_enabled = true;
    assert!(
        refresh_on
            .worker_startup_configuration()
            .metal_residency_refresh_enabled
    );
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &refresh_on),
        ConfigReloadDecision::RestartWorker { ref reloaded_fields, .. }
            if reloaded_fields == &["metal_residency_refresh_enabled".to_owned()]
    ));
    assert!(matches!(
        ConfigReloadDiff::compare(&refresh_on, &baseline),
        ConfigReloadDecision::RestartWorker { ref reloaded_fields, .. }
            if reloaded_fields == &["metal_residency_refresh_enabled".to_owned()]
    ));

    let mut directory_changed = sample_resolved_config();
    candidate_default_policy(&mut directory_changed).model_directory =
        PathBuf::from("/tmp/models-b");
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &directory_changed),
        ConfigReloadDecision::RestartWorker { ref reloaded_fields, .. }
            if reloaded_fields.contains(&"model_policies".to_owned())
    ));

    let mut roots_changed = sample_resolved_config();
    roots_changed.configured_model_directories = vec![PathBuf::from("/tmp/empty-model-root-b")];
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &roots_changed),
        ConfigReloadDecision::RestartWorker { ref reloaded_fields, .. }
            if reloaded_fields.contains(&"model_directories".to_owned())
    ));

    let mut cache_capacity_changed = sample_resolved_config();
    cache_capacity_changed.astro_ssd_prompt_cache_config =
        AstroSsdPromptCacheConfig::new(PathBuf::from("/tmp/astro-ssd-prompt-cache"), 2_000_000_000);
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &cache_capacity_changed),
        ConfigReloadDecision::RestartWorker { ref reloaded_fields, .. }
            if reloaded_fields.contains(&"ssd_prompt_cache".to_owned())
    ));

    let mut cache_disabled = sample_resolved_config();
    cache_disabled.astro_ssd_prompt_cache_enabled = false;
    assert!(matches!(
        ConfigReloadDiff::compare(&baseline, &cache_disabled),
        ConfigReloadDecision::RestartWorker { ref reloaded_fields, .. }
            if reloaded_fields.contains(&"astro_ssd_prompt_cache_enabled".to_owned())
    ));
}

#[test]
fn should_derive_distinct_resolved_generations_across_chat_and_image_model_changes() {
    let chat_catalog = HashMap::from([("default".to_owned(), sample_runtime_model_policy())]);
    let mut chat_model = sample_discovered_model("revision-a");
    let chat_gen_a = ResolvedConfigurationGeneration::derive(
        "document-generation",
        std::slice::from_ref(&chat_model),
        &chat_catalog,
        &[],
    )
    .expect("chat generation A");
    chat_model.revision = "revision-b".to_owned();
    let chat_gen_b = ResolvedConfigurationGeneration::derive(
        "document-generation",
        &[chat_model],
        &chat_catalog,
        &[],
    )
    .expect("chat generation B");
    assert_ne!(chat_gen_a, chat_gen_b);

    let image_catalog_a = HashMap::from([(
        "FLUX.2-klein-4B".to_owned(),
        image_runtime_model_policy("revision-a"),
    )]);
    let image_catalog_b = HashMap::from([(
        "FLUX.2-klein-4B".to_owned(),
        image_runtime_model_policy("revision-b"),
    )]);
    let image_gen_base = ResolvedConfigurationGeneration::derive(
        "document-generation",
        &[image_discovered_model("revision-a", false)],
        &image_catalog_a,
        &[],
    )
    .expect("image generation base");
    let image_gen_editing = ResolvedConfigurationGeneration::derive(
        "document-generation",
        &[image_discovered_model("revision-a", true)],
        &image_catalog_a,
        &[],
    )
    .expect("image generation with editing");
    let image_gen_revised = ResolvedConfigurationGeneration::derive(
        "document-generation",
        &[image_discovered_model("revision-b", false)],
        &image_catalog_b,
        &[],
    )
    .expect("image generation revised");
    assert_ne!(image_gen_base, image_gen_editing);
    assert_ne!(image_gen_base, image_gen_revised);
}

fn candidate_default_policy(candidate: &mut ResolvedRuntimeConfig) -> &mut RuntimeModelPolicy {
    Arc::make_mut(&mut candidate.model_policy_catalog)
        .get_mut("default")
        .expect("sample policy should exist")
}

pub(crate) fn sample_resolved_config() -> ResolvedRuntimeConfig {
    ResolvedRuntimeConfig {
        neural_engine_program_directory: "neural-engine-programs".into(),
        configuration_generation:
            "1111111111111111111111111111111111111111111111111111111111111111".to_owned(),
        worker_executable_path: PathBuf::from("/tmp/astronomical-inference-worker"),
        discovered_models: Vec::new(),
        model_discovery_diagnostics: Vec::new(),
        configured_model_directories: Vec::new(),
        model_policy_catalog: Arc::new(HashMap::from([(
            "default".to_owned(),
            sample_runtime_model_policy(),
        )])),
        unmatched_model_config_ids: Vec::new(),
        maximum_mlx_memory_bytes: None,
        parallel_slots: None,
        astro_ssd_prompt_cache_enabled: true,
        configured_astro_ssd_prompt_cache_enabled: None,
        metal_residency_refresh_enabled: false,
        idle_model_unload_seconds: 0,
        menu_bar_shows_progress_and_speed: false,
        menu_bar_shows_technical_details: false,
        global_neural_engine_prefill_mode: config::DEFAULT_NEURAL_ENGINE_PREFILL_MODE.to_owned(),
        skill_settings: Default::default(),
        configured_astro_ssd_prompt_cache_maximum_size_bytes: None,
        performance_attribution_enabled: false,
        astro_ssd_prompt_cache_config: AstroSsdPromptCacheConfig::new(
            PathBuf::from("/tmp/astro-ssd-prompt-cache"),
            50_000_000_000,
        ),
        bind_address: "127.0.0.1:6733".to_owned(),
        logging_config: LoggingConfig::new(
            PathBuf::from("/tmp/astronomical-logs"),
            LogLevel::Warn,
            7,
        ),
    }
}

pub(crate) fn sample_runtime_model_policy() -> RuntimeModelPolicy {
    RuntimeModelPolicy {
        model_directory: PathBuf::from("/tmp/models/default"),
        generation_defaults: crate::RuntimeModelGenerationDefaults {
            maximum_output_tokens: None,
            temperature_thousandths: None,
            top_p_thousandths: None,
            repetition_penalty_thousandths: None,
        },
        configured_maximum_context_tokens: None,
        default_maximum_context_tokens: 65_536,
        configured_chunking_fields: Default::default(),
        worker_model_configuration: WorkerModelConfiguration::Autoregressive(
            WorkerAutoregressiveModelConfiguration {
                model_id: "default".to_owned(),
                maximum_context_tokens: 65_536,
                maximum_output_tokens: 20_480,
                chunking: WorkerChunkingConfiguration {
                    prompt_processing_chunk_size_tokens: Some(2_048),
                    fixed_ssd_streaming_prompt_processing_chunk_size_tokens: 2_048,
                    full_attention_key_value_growth_tokens: 256,
                    prefill_graph_submission_layer_interval: 0,
                    experimental_ssd_paging_generation_graph_submission_layer_interval: 3,
                    ssd_prompt_cache_block_tokens: None,
                    ssd_prompt_cache_common_prefix_stride_blocks: 4,
                    experimental_in_memory_prefix_adoption_enabled: false,
                    experimental_neural_engine_prefill_enabled: false,
                    neural_engine_prefill_mode: None,
                    multi_token_prediction_draft_tokens: None,
                    kv_cache_format: None,
                },
            },
        ),
    }
}

fn sample_discovered_model(revision: &str) -> config::DiscoveredModel {
    crate::library::discovered_model_test_support::discovered_chat_model(
        "default",
        None,
        revision,
        "/fictional/models/default",
    )
}

fn image_discovered_model(revision: &str, supports_image_editing: bool) -> config::DiscoveredModel {
    config::DiscoveredModel {
        model_id: "FLUX.2-klein-4B".to_owned(),
        provider_model_id: Some("black-forest-labs/FLUX.2-klein-4B".to_owned()),
        model_family: config::FLUX2_KLEIN_MODEL_FAMILY,
        revision: revision.to_owned(),
        model_directory: PathBuf::from("/fictional/models/FLUX.2-klein-4B"),
        capabilities: ModelCapabilities::ImageGeneration(ImageGenerationCapabilities {
            supports_text_to_image: true,
            supports_image_editing,
            supports_multiple_reference_images: false,
            default_steps: 4,
            minimum_dimension_pixels: 64,
            maximum_dimension_pixels: 1_024,
            dimension_multiple_pixels: 16,
        }),
        license: Some(config::ModelLicense::Apache20),
        model_size_bytes: 4_000,
    }
}

fn image_runtime_model_policy(revision: &str) -> RuntimeModelPolicy {
    RuntimeModelPolicy {
        model_directory: PathBuf::from("/fictional/models/FLUX.2-klein-4B"),
        generation_defaults: crate::RuntimeModelGenerationDefaults {
            maximum_output_tokens: None,
            temperature_thousandths: None,
            top_p_thousandths: None,
            repetition_penalty_thousandths: None,
        },
        configured_maximum_context_tokens: None,
        default_maximum_context_tokens: 0,
        configured_chunking_fields: Default::default(),
        worker_model_configuration: WorkerModelConfiguration::ImageGeneration(
            WorkerImageGenerationModelConfiguration {
                model_id: "FLUX.2-klein-4B".to_owned(),
                model_family: "flux2_klein".to_owned(),
                artifact_revision: revision.to_owned(),
            },
        ),
    }
}
