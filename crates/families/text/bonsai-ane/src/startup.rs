//! Starting the pure-ANE Ternary-Bonsai family for the worker.

use std::path::PathBuf;

use bonsai_ane_discovery::{BonsaiAneManifest, BonsaiAneManifestError};
use engine_core::InferenceEngineError;
use thiserror::Error;

use crate::chat::{BonsaiAneChatError, BonsaiAneGenerationProcessor, BonsaiAneRequestLimits};
use crate::engine::{BonsaiAneInferenceExecution, BonsaiAneTextEngine};

/// Parameters supplied by the worker when launching a pure-ANE Bonsai bundle.
pub struct BonsaiAneChatStart {
    pub model_directory: PathBuf,
    pub model_id: String,
    pub maximum_context_tokens: u32,
    pub maximum_output_tokens: u32,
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
    let model_directory = chat_start.model_directory;
    let inference_engine = BonsaiAneTextEngine::new(move || {
        BonsaiAneInferenceExecution::new(model_directory, eos_token_ids)
    })?;
    Ok(BonsaiAneChatStartup {
        generation_processor,
        inference_engine,
    })
}
