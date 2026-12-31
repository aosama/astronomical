//! Read-only artifact views that decouple `qwen-format` from `qwen-core`'s
//! `ValidatedQwen3_5Artifact` (which carries `expert-atlas`, `prism-hadamard`,
//! and `model-discovery` sidecar metadata).

#[cfg(feature = "direct-mlx")]
use artifact_validation::{ArtifactValidationError, TensorSourceId, ValidatedWeightsFile};

#[cfg(feature = "direct-mlx")]
use super::Qwen3_5ShardIndex;
use crate::configuration::Qwen3_5Config;
use crate::vision::Qwen3_5VisionConfig;

/// Stateless read-only view of a validated Qwen artifact needed by the
/// tokenizer, generation processor, and image processor.
pub trait QwenFormatArtifact {
    fn config(&self) -> &Qwen3_5Config;
    fn vision_config(&self) -> Option<&Qwen3_5VisionConfig>;
    fn supports_image_input(&self) -> bool;
    fn model_id(&self) -> &str;
    fn max_output_tokens(&self) -> u32;
    fn tokenizer_bytes(&self) -> Option<&[u8]>;
    fn tiktoken_tokenizer_bytes(&self) -> Option<(&[u8], &[u8])>;
    fn generation_config_bytes(&self) -> Option<&[u8]>;
    /// Largest compiled pixel budget when an external vision sidecar caps
    /// image resolution below the processor default.
    fn max_vision_pixel_budget(&self) -> Option<u64> {
        None
    }
}

/// Source-handoff view used to bind vision-tower tensors from separate
/// safetensors sidecar files without reopening paths or reparsing headers.
#[cfg(feature = "direct-mlx")]
pub trait QwenVisionSidecarArtifact: QwenFormatArtifact {
    fn shard_index(&self) -> &Qwen3_5ShardIndex;
    fn source_ids_for_file_names(
        &self,
        file_names: &[String],
    ) -> Result<Vec<TensorSourceId>, ArtifactValidationError>;
    fn take_safetensors_sources(
        &mut self,
        source_ids: &[TensorSourceId],
    ) -> Result<Vec<ValidatedWeightsFile>, ArtifactValidationError>;
}
