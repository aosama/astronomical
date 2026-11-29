//! Settings the worker hands every chat family's startup, and the bundle
//! this family's startup returns. The construction trait lives in
//! `model-serving`, which wraps the processor, so this crate does not
//! depend on that one.

use std::path::PathBuf;

use config::AstroSsdPromptCacheConfig;
use ipc_protocol::WorkerDecodeAstroExpertCachePolicy;

use crate::{EnginePlacement, Qwen3_5GenerationProcessor};

use super::ModelFamilyInferenceEngine;

/// The worker's settings every chat family's startup reads.
#[derive(Clone)]
pub struct ChatFamilySettings {
    pub effective_mlx_memory_ceiling_bytes: usize,
    pub mlx_buffer_cache_limit_bytes: usize,
    pub astro_ssd_prompt_cache_config: AstroSsdPromptCacheConfig,
    /// `None` keeps programs out of the `astro_neural_engine_program_cache`,
    /// which costs a slower load and nothing else.
    pub neural_engine_program_directory: Option<PathBuf>,
    pub performance_attribution_enabled: bool,
    pub decode_astro_expert_cache_policy: WorkerDecodeAstroExpertCachePolicy,
    pub performance_attribution_log_path: PathBuf,
    pub astro_ssd_prompt_cache_enabled: bool,
}

/// What Qwen 3.5 startup returns: the processor, the engine, and whether
/// the MLX memory limit holds the whole model. `model-serving` wraps the
/// processor; this crate does not name that wrapper.
pub struct Qwen3_5ChatStartup {
    pub generation_processor: Qwen3_5GenerationProcessor,
    pub inference_engine: ModelFamilyInferenceEngine,
    pub engine_placement: EnginePlacement,
}
