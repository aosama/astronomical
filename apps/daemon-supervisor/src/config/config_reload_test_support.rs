//! Shared sample `ResolvedRuntimeConfig` and `RuntimeModelPolicy` fixtures for
//! daemon unit and IPC tests.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use crate::{ResolvedRuntimeConfig, RuntimeModelGenerationDefaults, RuntimeModelPolicy};
use config::{AstroSsdPromptCacheConfig, LogLevel, LoggingConfig};
use ipc_protocol::{
    WorkerAutoregressiveModelConfiguration, WorkerChunkingConfiguration, WorkerModelConfiguration,
};

#[must_use]
pub fn sample_resolved_config() -> ResolvedRuntimeConfig {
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
        bind_address: "127.0.0.1:6700".to_owned(),
        logging_config: LoggingConfig::new(
            PathBuf::from("/tmp/astronomical-logs"),
            LogLevel::Warn,
            7,
        ),
    }
}

#[must_use]
pub fn sample_runtime_model_policy() -> RuntimeModelPolicy {
    RuntimeModelPolicy {
        model_directory: PathBuf::from("/tmp/models/default"),
        generation_defaults: RuntimeModelGenerationDefaults {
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
