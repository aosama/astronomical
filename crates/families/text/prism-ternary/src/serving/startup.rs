//! Starting the isolated PrismML folded ternary chat family for the worker,
//! matching the `inkling2` and `bonsai-ane` startup contract.

use engine_core::InferenceEngineError;
use qwen_format::text::{Qwen3_5GenerationProcessor, Qwen3_5TokenizerError};
use text_generation::TextChatStartCommon;
use thiserror::Error;

use crate::artifact::{PrismTernaryArtifactValidationError, PrismTernaryArtifactValidator};
use crate::serving::engine::{PrismTernaryInferenceExecution, PrismTernaryTextEngine};

/// Parameters supplied by the worker when launching a folded ternary pack.
pub type PrismTernaryChatStart = TextChatStartCommon;

/// The chat processor and owner-thread inference engine before `load()`.
pub struct PrismTernaryChatStartup {
    pub generation_processor: Qwen3_5GenerationProcessor,
    pub inference_engine: PrismTernaryTextEngine,
}

/// Why startup failed before the worker reached `load()`.
#[derive(Debug, Error)]
pub enum PrismTernaryStartupError {
    #[error("the folded ternary pack is invalid: {0}")]
    Artifact(#[from] PrismTernaryArtifactValidationError),
    #[error("the folded ternary tokenizer cannot be used: {0}")]
    Tokenizer(#[from] Qwen3_5TokenizerError),
    #[error("the folded ternary model is missing tokenizer.json")]
    MissingTokenizer,
    #[error("the Prism ternary owner thread could not start: {0}")]
    Engine(#[from] InferenceEngineError),
}

/// Validates a folded ternary pack and builds its Qwen-dialect generation
/// processor and owner-thread inference engine for the worker.
pub fn start_prism_ternary_chat(
    chat_start: PrismTernaryChatStart,
) -> Result<PrismTernaryChatStartup, PrismTernaryStartupError> {
    let artifact = PrismTernaryArtifactValidator::new().validate(
        &chat_start.model_directory,
        chat_start.maximum_output_tokens,
    )?;
    let tokenizer_bytes = artifact
        .tokenizer_bytes()
        .ok_or(PrismTernaryStartupError::MissingTokenizer)?;
    let generation_processor = Qwen3_5GenerationProcessor::from_folded_pack_text_dialect(
        tokenizer_bytes,
        &chat_start.model_id,
        artifact.config().vocabulary_size(),
        artifact.config().maximum_position_count(),
        chat_start.maximum_context_tokens,
        chat_start.maximum_output_tokens,
        true,
        chat_start.performance_attribution_enabled,
    )?;
    #[cfg(feature = "direct-mlx")]
    let inference_engine = {
        let model_directory = chat_start.model_directory;
        let active_memory_limit_bytes = chat_start.active_memory_limit_bytes;
        let mlx_buffer_cache_limit_bytes = chat_start.mlx_buffer_cache_limit_bytes;
        let max_output_tokens = chat_start.maximum_output_tokens;
        let chunk_size_tokens = chat_start
            .chunking
            .prompt_processing_chunk_size_tokens
            .unwrap_or(512) as usize;
        PrismTernaryTextEngine::new(move || {
            PrismTernaryInferenceExecution::new(
                model_directory,
                active_memory_limit_bytes,
                mlx_buffer_cache_limit_bytes,
                max_output_tokens,
                chunk_size_tokens,
            )
        })?
    };
    #[cfg(not(feature = "direct-mlx"))]
    let inference_engine =
        PrismTernaryTextEngine::new(PrismTernaryInferenceExecution::unavailable)?;
    Ok(PrismTernaryChatStartup {
        generation_processor,
        inference_engine,
    })
}
