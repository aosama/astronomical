//! Starting the pure-ANE Ternary-Bonsai family for the worker.

use std::path::PathBuf;

use engine_core::{AstroSsdPromptCacheDiskStoreConfig, InferenceEngineError};
use ipc_protocol::WorkerChunkingConfiguration;
use model_discovery::families::bonsai_ane::{
    BonsaiAneManifest, BonsaiAneManifestError, bundle_revision,
};
use thiserror::Error;

use crate::chat::{BonsaiAneChatError, BonsaiAneGenerationProcessor, BonsaiAneRequestLimits};
use crate::engine::{BonsaiAneInferenceExecution, BonsaiAneTextEngine};
use crate::prompt_cache_session::BonsaiAnePromptCacheConfig;

/// Parameters supplied by the worker when launching a pure-ANE Bonsai bundle.
pub struct BonsaiAneChatStart {
    pub model_directory: PathBuf,
    pub model_id: String,
    pub active_memory_limit_bytes: usize,
    pub maximum_context_tokens: u32,
    pub maximum_output_tokens: u32,
    pub chunking: WorkerChunkingConfiguration,
    /// Shared global `astro_ssd_prompt_cache` store configuration, or `None`
    /// when `astro_ssd_prompt_cache` is turned off.
    pub astro_ssd_prompt_cache: Option<AstroSsdPromptCacheDiskStoreConfig>,
}

/// The chat processor and pure-ANE inference engine before `load()`.
pub struct BonsaiAneChatStartup {
    pub generation_processor: BonsaiAneGenerationProcessor,
    pub inference_engine: BonsaiAneTextEngine,
}

/// Why startup failed before the worker reached `load()`.
#[derive(Debug, Error)]
pub enum BonsaiAneStartupError {
    #[error("the Neural Engine model manifest cannot be read: {0}")]
    Manifest(#[from] BonsaiAneManifestError),
    #[error("the model's chat format cannot be used: {0}")]
    ChatFormat(#[from] BonsaiAneChatError),
    #[error("the Neural Engine owner thread could not start: {0}")]
    Engine(#[from] InferenceEngineError),
}

/// Builds the processor and owner-thread engine for a pure-ANE Bonsai bundle.
pub fn start_bonsai_ane_chat(
    chat_start: BonsaiAneChatStart,
) -> Result<BonsaiAneChatStartup, BonsaiAneStartupError> {
    let manifest = BonsaiAneManifest::read_from_directory(&chat_start.model_directory)?;
    let native_context = u32::try_from(manifest.context_slots).unwrap_or(u32::MAX);
    let context_window = chat_start.maximum_context_tokens.min(native_context);
    let max_output_tokens = chat_start
        .maximum_output_tokens
        .min(context_window.saturating_sub(1));
    let generation_processor = BonsaiAneGenerationProcessor::for_bundle(
        &chat_start.model_directory,
        &chat_start.model_id,
        BonsaiAneRequestLimits {
            context_window,
            max_output_tokens,
        },
        manifest.vision.as_ref(),
    )?;
    let eos_token_ids = generation_processor.eos_token_ids().to_vec();
    let model_revision = bundle_revision(&chat_start.model_directory);
    let prompt_cache_config =
        chat_start
            .astro_ssd_prompt_cache
            .map(|root_config| BonsaiAnePromptCacheConfig {
                disk_store_config: root_config.for_model(&chat_start.model_id, &model_revision),
                model_id: chat_start.model_id,
                model_revision,
                active_memory_limit_bytes: u64::try_from(chat_start.active_memory_limit_bytes)
                    .unwrap_or(u64::MAX),
                configured_block_tokens: chat_start.chunking.ssd_prompt_cache_block_tokens,
                common_prefix_stride_blocks: chat_start
                    .chunking
                    .ssd_prompt_cache_common_prefix_stride_blocks,
            });
    let model_directory = chat_start.model_directory;
    let inference_engine = BonsaiAneTextEngine::new(move || {
        let execution = BonsaiAneInferenceExecution::new(model_directory, eos_token_ids);
        match prompt_cache_config {
            Some(config) => execution.with_astro_ssd_prompt_cache(config),
            None => execution,
        }
    })?;
    Ok(BonsaiAneChatStartup {
        generation_processor,
        inference_engine,
    })
}
