use std::path::PathBuf;

use config::{
    AstroSsdPromptCacheConfig, AstronomicalConfig, AstronomicalConfigError, LogLevel,
    LoggingConfig, write_default_model, write_maximum_mlx_memory_gb,
};

use super::write_config;

mod astro_ssd_prompt_cache;
mod chunking;
mod chunking_enum_settings;
mod default_model;
mod idle_model_unload;
mod local_api_base_urls;
mod logging;
mod maximum_mlx_memory;
mod menu_bar;
mod metal_residency_refresh;
mod migration;
mod model_config;
mod prompt_processing_chunk_sizing;
mod retired_sharing;
mod runtime;
mod runtime_instance;
mod skill;
