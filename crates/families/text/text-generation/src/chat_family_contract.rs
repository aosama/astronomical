//! Family-neutral chat-serving contract shared by every text family and
//! `model-serving` (issues #2473, #2994).
//!
//! Lives in `text-generation` (the text modality shell) rather than `qwen35`
//! so non-Qwen text families (`inkling2`, `bonsai-ane`, and future families)
//! can compile and serve through `model-serving` without enabling `qwen35`.

use std::path::PathBuf;

use engine_core::{AstroSsdPromptCacheDiskStoreConfig, DynInferenceEngine};
use ipc_protocol::{WorkerChunkingConfiguration, WorkerDecodeAstroExpertCachePolicy};

use crate::TextInferenceRequest;

/// Whichever chat engine the factory built, erased behind one worker-facing
/// trait object.
pub type ModelFamilyInferenceEngine = Box<dyn DynInferenceEngine<TextInferenceRequest> + Sync>;

/// Boxes a chat family's engine as the engine the worker holds.
pub fn boxed_chat_engine<Engine>(chat_engine: Engine) -> ModelFamilyInferenceEngine
where
    Engine: DynInferenceEngine<TextInferenceRequest> + Sync + 'static,
{
    Box::new(chat_engine)
}

/// The worker's settings every chat family's startup reads.
#[derive(Clone)]
pub struct ChatFamilySettings {
    pub effective_mlx_memory_ceiling_bytes: usize,
    pub mlx_buffer_cache_limit_bytes: usize,
    pub astro_ssd_prompt_cache_config: AstroSsdPromptCacheDiskStoreConfig,
    /// `None` keeps programs out of the `astro_neural_engine_program_cache`,
    /// which costs a slower load and nothing else.
    pub neural_engine_program_directory: Option<PathBuf>,
    pub performance_attribution_enabled: bool,
    pub decode_astro_expert_cache_policy: WorkerDecodeAstroExpertCachePolicy,
    pub performance_attribution_log_path: PathBuf,
    pub astro_ssd_prompt_cache_enabled: bool,
    /// Optional explicit upper bound (`1..=8`) on concurrent serving slots;
    /// `None` lets `MemoryLedger` govern admission automatically (#3093).
    pub requested_parallel_slots: Option<u8>,
}

/// Parameters resolved by the worker before launching any isolated chat family
/// engine (`inkling2`, `prism-ternary`, and upcoming Stage C families).
pub struct TextChatStartCommon {
    pub model_directory: PathBuf,
    pub model_id: String,
    pub active_memory_limit_bytes: usize,
    pub mlx_buffer_cache_limit_bytes: usize,
    pub maximum_context_tokens: u32,
    pub maximum_output_tokens: u32,
    pub chunking: WorkerChunkingConfiguration,
    pub performance_attribution_enabled: bool,
    /// Where requests are saved and restored, or `None` when the
    /// `astro_ssd_prompt_cache` is turned off.
    pub astro_ssd_prompt_cache: Option<AstroSsdPromptCacheDiskStoreConfig>,
}
