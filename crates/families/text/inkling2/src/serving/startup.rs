//! Starting the family for the worker: the chat processor and the engine.

use std::path::PathBuf;

use engine_core::InferenceEngineError;
use ipc_protocol::WorkerChunkingConfiguration;
use model_primitives::{PerformanceAttribution, PerformanceAttributionLog};
use text_generation::generation_loop::engine_construction::TextMlxEngineConstructors;
use text_generation::generation_loop::execution_core::TextExecutionCoreSettings;
use text_generation::generation_loop::prompt_processing_chunk_sizer::PromptProcessingChunkSizer;
use text_generation::generation_loop::serving_artifact::TextServingArtifact;

use crate::chat::{Inkling2GenerationProcessor, InklingRequestLimits};

use super::artifact::ValidatedInkling2Artifact;
use super::engine_state::{Inkling2EngineSettings, Inkling2TextEngine};

/// The prompt chunk when the configuration names none. Attention here
/// builds a score for every query against every key, so memory grows with
/// the square of the chunk; 1,024 tokens is the size the reference contract
/// reads and needs about 1 GB of working buffers. The profile of issue
/// #2772 decides whether a larger chunk pays.
const DEFAULT_PROMPT_CHUNK_TOKENS: u32 = 1_024;

/// What the worker resolves before this family starts.
pub struct Inkling2ChatStart {
    pub model_directory: PathBuf,
    pub model_id: String,
    pub active_memory_limit_bytes: usize,
    pub mlx_buffer_cache_limit_bytes: usize,
    pub maximum_context_tokens: u32,
    pub maximum_output_tokens: u32,
    pub chunking: WorkerChunkingConfiguration,
    pub performance_attribution_enabled: bool,
}

/// The family's processor and its engine, not yet loaded.
pub struct Inkling2ChatStartup {
    pub generation_processor: Inkling2GenerationProcessor,
    pub inference_engine: Inkling2TextEngine,
}

#[derive(Debug, thiserror::Error)]
pub enum Inkling2StartupError {
    #[error("the model's tokenizer could not be read")]
    UnreadableTokenizer,
    #[error("the model's tokenizer is not this model's: {0}")]
    Tokenizer(String),
    #[error("the model folder cannot be served: {0}")]
    Artifact(String),
    #[error("the prompt chunk size is not usable: {0}")]
    PromptChunk(String),
    #[error("the engine could not start: {0}")]
    Engine(#[from] InferenceEngineError),
}

pub fn start_inkling2_chat(
    chat_start: Inkling2ChatStart,
) -> Result<Inkling2ChatStartup, Inkling2StartupError> {
    let tokenizer_json = std::fs::read(chat_start.model_directory.join("tokenizer.json"))
        .map_err(|_| Inkling2StartupError::UnreadableTokenizer)?;
    let generation_processor = Inkling2GenerationProcessor::new(
        &tokenizer_json,
        &chat_start.model_id,
        InklingRequestLimits {
            context_window: chat_start.maximum_context_tokens,
            max_output_tokens: chat_start.maximum_output_tokens,
        },
        chat_start.performance_attribution_enabled,
    )
    .map_err(|failure| Inkling2StartupError::Tokenizer(failure.to_string()))?;
    let validated_artifact = ValidatedInkling2Artifact::validate(
        &chat_start.model_directory,
        &chat_start.model_id,
        generation_processor.end_of_sequence_token_ids().to_vec(),
    )
    .map_err(|failure| Inkling2StartupError::Artifact(failure.to_string()))?;
    let maximum_context_tokens = chat_start
        .maximum_context_tokens
        .min(validated_artifact.maximum_position_count());
    let prompt_processing_chunk_sizer = PromptProcessingChunkSizer::for_chunk_size_tokens(
        chat_start
            .chunking
            .prompt_processing_chunk_size_tokens
            .unwrap_or(DEFAULT_PROMPT_CHUNK_TOKENS),
    )
    .map_err(|failure| Inkling2StartupError::PromptChunk(failure.to_string()))?;
    let inference_engine = Inkling2TextEngine::new_with_execution_core_settings(
        TextExecutionCoreSettings {
            validated_artifact,
            active_memory_limit_bytes: chat_start.active_memory_limit_bytes,
            mlx_buffer_cache_limit_bytes: chat_start.mlx_buffer_cache_limit_bytes,
            astro_ssd_prompt_cache_disk_store_config: None,
            prompt_processing_chunk_sizer,
            // The loop forces this token to close reasoning that outruns a
            // budget; this model's reasoning closes with its end of message.
            think_end_token_id: generation_processor.end_of_message_token_id(),
            model_directory: chat_start.model_directory,
            maximum_context_tokens,
            chunking: chat_start.chunking,
            model_loading_performance_attribution: PerformanceAttribution::disabled(),
            performance_attribution_log: PerformanceAttributionLog::disabled(),
        },
        Inkling2EngineSettings,
    )?;
    Ok(Inkling2ChatStartup {
        generation_processor,
        inference_engine,
    })
}

#[cfg(test)]
#[path = "startup_tests.rs"]
mod startup_tests;
