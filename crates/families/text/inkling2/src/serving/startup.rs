//! Starting the family for the worker: the chat processor and the engine.

use std::path::PathBuf;

use config::AstroSsdPromptCacheConfig;
use engine_core::{AstroSsdPromptCacheDiskStoreConfig, InferenceEngineError};
use ipc_protocol::WorkerChunkingConfiguration;
use model_primitives::{PerformanceAttribution, PerformanceAttributionLog};
use text_generation::generation_loop::engine_construction::TextMlxEngineConstructors;
use text_generation::generation_loop::execution_core::TextExecutionCoreSettings;
use text_generation::generation_loop::prompt_processing_chunk_sizer::PromptProcessingChunkSizer;
use text_generation::generation_loop::serving_artifact::TextServingArtifact;

use crate::chat::{Inkling2GenerationProcessor, Inkling2RequestLimits};
use crate::vision::PictureTiling;

use super::engine::Inkling2TextEngine;
use super::pack_artifact::ValidatedInkling2Artifact;

/// The prompt chunk when the configuration names none. A 1,024-token chunk
/// needs about 1.7 GB of working memory at any context length (attention
/// scores its queries in blocks); a larger chunk needs proportionally more.
/// The speed profile of issue #2775 decides whether a larger chunk pays.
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
    /// Where requests are saved and restored, or `None` when the
    /// `astro_ssd_prompt_cache` is turned off.
    pub astro_ssd_prompt_cache: Option<AstroSsdPromptCacheConfig>,
}

/// The family's processor and its engine, not yet loaded.
pub struct Inkling2ChatStartup {
    pub generation_processor: Inkling2GenerationProcessor,
    pub inference_engine: Inkling2TextEngine,
}

#[derive(Debug, thiserror::Error)]
pub enum Inkling2StartupError {
    #[error("the model's chat format cannot be used: {0}")]
    ChatFormat(String),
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
    let generation_processor = Inkling2GenerationProcessor::for_pack(
        &chat_start.model_directory,
        &chat_start.model_id,
        Inkling2RequestLimits {
            context_window: chat_start.maximum_context_tokens,
            max_output_tokens: chat_start.maximum_output_tokens,
        },
        chat_start.performance_attribution_enabled,
    )
    .map_err(|failure| Inkling2StartupError::ChatFormat(failure.to_string()))?;
    let validated_artifact = ValidatedInkling2Artifact::validate(
        &chat_start.model_directory,
        &chat_start.model_id,
        generation_processor.end_of_sequence_token_ids().to_vec(),
    )
    .map_err(|failure| Inkling2StartupError::Artifact(failure.to_string()))?;
    let generation_processor =
        with_pictures_when_served(generation_processor, &validated_artifact)?;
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
    let astro_ssd_prompt_cache_disk_store_config =
        chat_start
            .astro_ssd_prompt_cache
            .as_ref()
            .map(|astro_ssd_prompt_cache| {
                disk_store_config(astro_ssd_prompt_cache, &validated_artifact)
            });
    let inference_engine = Inkling2TextEngine::new_with_execution_core_settings(
        TextExecutionCoreSettings {
            validated_artifact,
            active_memory_limit_bytes: chat_start.active_memory_limit_bytes,
            mlx_buffer_cache_limit_bytes: chat_start.mlx_buffer_cache_limit_bytes,
            astro_ssd_prompt_cache_disk_store_config,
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
        (),
    )?;
    Ok(Inkling2ChatStartup {
        generation_processor,
        inference_engine,
    })
}

/// This pack's own folder of the `astro_ssd_prompt_cache`, named by its id
/// and revision, so another pack or another revision never reads its blocks.
fn disk_store_config(
    astro_ssd_prompt_cache: &AstroSsdPromptCacheConfig,
    validated_artifact: &ValidatedInkling2Artifact,
) -> AstroSsdPromptCacheDiskStoreConfig {
    let per_model = astro_ssd_prompt_cache
        .for_model(validated_artifact.model_id(), validated_artifact.revision());
    AstroSsdPromptCacheDiskStoreConfig::new(
        per_model
            .active_model_astro_ssd_prompt_cache_directory()
            .clone(),
        per_model
            .global_astro_ssd_prompt_cache_root_directory()
            .clone(),
        per_model.global_astro_ssd_prompt_cache_maximum_size_bytes(),
    )
}

/// A pack with a vision tower reads pictures, cut the way its tower reads
/// them; a text-only pack refuses them.
fn with_pictures_when_served(
    generation_processor: Inkling2GenerationProcessor,
    validated_artifact: &ValidatedInkling2Artifact,
) -> Result<Inkling2GenerationProcessor, Inkling2StartupError> {
    let Some(vision) = validated_artifact.description().vision else {
        return Ok(generation_processor);
    };
    let tiling = PictureTiling {
        patch_edge_pixels: u32::try_from(vision.patch_edge_pixels).unwrap_or(0),
        merge_size: u32::try_from(vision.merge_size).unwrap_or(0),
    };
    generation_processor
        .with_pictures(tiling, vision.stated_image_token_id)
        .map_err(|failure| Inkling2StartupError::ChatFormat(failure.to_string()))
}

#[cfg(test)]
#[path = "startup_tests.rs"]
mod startup_tests;
