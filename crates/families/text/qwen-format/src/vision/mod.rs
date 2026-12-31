pub mod image_processor;
#[cfg(feature = "direct-mlx")]
mod vision_attention;

#[cfg(feature = "direct-mlx")]
mod pipelined_visual_embeddings;
#[cfg(all(test, feature = "direct-mlx"))]
#[path = "vision_attention_tests.rs"]
mod vision_attention_tests;
mod vision_config;
#[cfg(feature = "direct-mlx")]
mod vision_encoder;
#[cfg(any(test, feature = "test-support", feature = "direct-mlx"))]
pub mod vision_input_plan;
#[cfg(feature = "direct-mlx")]
mod vision_model;
#[cfg(feature = "direct-mlx")]
mod vision_rotary_embedding;
#[cfg(feature = "direct-mlx")]
mod vision_tensor_source;
pub mod vision_tensor_spec;
#[cfg(feature = "direct-mlx")]
mod vision_weights;
mod visual_astro_ssd_prompt_cache_identity;
#[cfg(feature = "direct-mlx")]
pub mod visual_embedding_injection;
pub mod visual_embeddings;
#[cfg(feature = "direct-mlx")]
pub mod visual_embeddings_runtime;

#[cfg(any(test, feature = "test-support", feature = "direct-mlx"))]
pub use image_processor::ImageGrid;

pub use image_processor::{ProcessedImage, Qwen3_5ImageProcessingError, Qwen3_5ImageProcessor};
#[cfg(feature = "direct-mlx")]
pub use pipelined_visual_embeddings::{
    PipelinedVisualPlacement, PipelinedVisualPrefillState, PreparedSessionVisualEmbeddings,
    VisualEmbeddingResolutionInputs, prepare_pipelined_or_resolved_visual_embeddings,
};
#[cfg(feature = "direct-mlx")]
pub use vision_attention::Qwen3_5VisionPaddingZeroCache;
pub use vision_config::Qwen3_5VisionConfig;
#[cfg(feature = "direct-mlx")]
pub use vision_encoder::{PendingSingleImageEncode, Qwen3_5VisionEncoder};
#[cfg(feature = "direct-mlx")]
pub use vision_model::Qwen3_5VisionModel;
pub use vision_tensor_spec::qwen3_5_vision_tensor_profiles;
#[cfg(feature = "direct-mlx")]
pub use vision_tensor_spec::qwen3_5_vision_tensor_profiles_for_model;
#[cfg(feature = "direct-mlx")]
pub use vision_weights::Qwen3_5VisionWeights;
#[cfg(feature = "direct-mlx")]
pub use vision_weights::VisionTensorLocation;
pub use visual_astro_ssd_prompt_cache_identity::{
    Qwen3_5VisualAstroSsdPromptCacheIdentityPlan,
    Qwen3_5VisualAstroSsdPromptCacheIdentityPlanError,
    plan_qwen3_5_visual_astro_ssd_prompt_cache_block_inputs,
};
#[cfg(feature = "direct-mlx")]
pub use visual_embedding_injection::qwen3_5_inject_visual_embeddings;
pub use visual_embeddings::{
    Qwen3_5VisualEmbeddingSuffixPlan, Qwen3_5VisualEmbeddingSuffixPlanError,
    Qwen3_5VisualEmbeddingTokenSpan, plan_qwen3_5_visual_embedding_suffix,
    plan_qwen3_5_visual_embedding_token_spans,
};

#[cfg(feature = "direct-mlx")]
pub use super::artifacts::QwenVisionSidecarArtifact;
pub use super::configuration::Qwen3_5ConfigError;
#[cfg(feature = "direct-mlx")]
pub use text_generation::execution_error::TextExecutionError;
#[cfg(feature = "direct-mlx")]
pub use visual_embeddings_runtime::{
    VisualEmbeddingEngineContext, resolve_visual_embeddings_for_processed_images,
    resolve_visual_embeddings_for_processed_images_with_progress,
};

#[cfg(feature = "direct-mlx")]
pub use vision_input_plan::Qwen3_5VisionInputPlan;
