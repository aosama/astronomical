//! Shared core validated artifact fields and SafeTensors source-handoff
//! implementations reused across Qwen-family validated artifacts.

use std::collections::{BTreeMap, HashMap};

#[cfg(feature = "direct-mlx")]
use artifact_validation::ValidatedStoredTensorRange;
use artifact_validation::{
    ArtifactValidationError, TensorInventory, TensorSemanticRole, TensorSourceId,
    ValidatedRequiredFile, ValidatedSafetensorsSource, ValidatedWeightsFile,
};

use super::artifact_traits::QwenFormatArtifact;
#[cfg(feature = "direct-mlx")]
use super::artifact_traits::QwenVisionSidecarArtifact;
use super::validated_sources;
use super::{Qwen3_5Config, Qwen3_5ShardIndex, Qwen3_5VisionConfig};

/// Delegates `Deref`/`DerefMut` to a wrapper's `core: ValidatedQwenArtifactCore`
/// field so every Qwen-family validated artifact exposes the shared metadata
/// and SafeTensors helpers without repeating trait boilerplate.
#[macro_export]
macro_rules! impl_deref_qwen_artifact_core {
    ($artifact_type:ty) => {
        impl std::ops::Deref for $artifact_type {
            type Target = $crate::artifacts::ValidatedQwenArtifactCore;

            fn deref(&self) -> &Self::Target {
                &self.core
            }
        }

        impl std::ops::DerefMut for $artifact_type {
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.core
            }
        }
    };
}

/// Common validated metadata and SafeTensors ownership shared by Qwen-family
/// artifacts (e.g. `prism-ternary` folded packs).
#[derive(Debug)]
pub struct ValidatedQwenArtifactCore {
    pub config: Qwen3_5Config,
    pub vision_config: Option<Qwen3_5VisionConfig>,
    pub required_files: HashMap<String, ValidatedRequiredFile>,
    pub shard_index: Qwen3_5ShardIndex,
    pub tensor_inventory: TensorInventory,
    pub safetensors_sources: HashMap<TensorSourceId, ValidatedSafetensorsSource>,
    pub source_id_by_file_name: BTreeMap<String, TensorSourceId>,
    pub total_payload_bytes: u64,
    pub has_validated_vision_tower: bool,
    pub model_id: String,
    pub revision: String,
    pub max_output_tokens: u32,
}

impl ValidatedQwenArtifactCore {
    #[must_use]
    pub const fn config(&self) -> &Qwen3_5Config {
        &self.config
    }

    #[must_use]
    pub const fn vision_config(&self) -> Option<&Qwen3_5VisionConfig> {
        self.vision_config.as_ref()
    }

    #[must_use]
    pub const fn shard_index(&self) -> &Qwen3_5ShardIndex {
        &self.shard_index
    }

    #[must_use]
    pub const fn tensor_inventory(&self) -> &TensorInventory {
        &self.tensor_inventory
    }

    #[must_use]
    pub const fn supports_image_input(&self) -> bool {
        self.has_validated_vision_tower
    }

    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    #[must_use]
    pub fn revision(&self) -> &str {
        &self.revision
    }

    #[must_use]
    pub const fn max_output_tokens(&self) -> u32 {
        self.max_output_tokens
    }

    #[must_use]
    pub const fn total_payload_bytes(&self) -> u64 {
        self.total_payload_bytes
    }

    #[must_use]
    pub fn tokenizer_bytes(&self) -> Option<&[u8]> {
        self.required_files
            .get("tokenizer.json")
            .and_then(ValidatedRequiredFile::captured_bytes)
    }

    #[must_use]
    pub fn generation_config_bytes(&self) -> Option<&[u8]> {
        self.required_files
            .get("generation_config.json")
            .and_then(ValidatedRequiredFile::captured_bytes)
    }

    /// Returns captured `(tiktoken.model, tokenizer_config.json)` bytes when
    /// the artifact ships Qwen4's native tiktoken vocabulary instead of
    /// `tokenizer.json`.
    #[must_use]
    pub fn tiktoken_tokenizer_bytes(&self) -> Option<(&[u8], &[u8])> {
        let tiktoken_model_bytes = self
            .required_files
            .get("tiktoken.model")
            .and_then(ValidatedRequiredFile::captured_bytes)?;
        let tokenizer_config_bytes = self
            .required_files
            .get("tokenizer_config.json")
            .and_then(ValidatedRequiredFile::captured_bytes)?;
        Some((tiktoken_model_bytes, tokenizer_config_bytes))
    }

    #[must_use]
    pub fn payload_bytes_for_semantic_role(
        &self,
        semantic_role: TensorSemanticRole,
    ) -> Option<u64> {
        validated_sources::payload_bytes_for_role(
            &self.tensor_inventory,
            &self.safetensors_sources,
            semantic_role,
            |_| true,
        )
    }

    #[must_use]
    pub fn resident_text_weight_payload_bytes(&self) -> Option<u64> {
        self.payload_bytes_for_semantic_role(TensorSemanticRole::Target)
    }

    pub fn source_id_for_file_name(
        &self,
        file_name: &str,
    ) -> Result<TensorSourceId, ArtifactValidationError> {
        validated_sources::source_id_for_file_name(&self.source_id_by_file_name, file_name)
    }

    pub fn take_safetensors_source(
        &mut self,
        source_id: TensorSourceId,
    ) -> Result<ValidatedWeightsFile, ArtifactValidationError> {
        validated_sources::take_safetensors_source(
            &mut self.safetensors_sources,
            &self.source_id_by_file_name,
            source_id,
        )
    }

    #[cfg(feature = "direct-mlx")]
    pub fn tensor_file_range(
        &self,
        canonical_name: &str,
    ) -> Option<(ValidatedStoredTensorRange<'_>, &ValidatedSafetensorsSource)> {
        validated_sources::tensor_file_range(
            &self.tensor_inventory,
            &self.safetensors_sources,
            canonical_name,
        )
    }

    pub fn source_ids_for_file_names(
        &self,
        file_names: &[String],
    ) -> Result<Vec<TensorSourceId>, ArtifactValidationError> {
        validated_sources::source_ids_for_file_names(&self.source_id_by_file_name, file_names)
    }

    pub fn take_safetensors_sources(
        &mut self,
        source_ids: &[TensorSourceId],
    ) -> Result<Vec<ValidatedWeightsFile>, ArtifactValidationError> {
        validated_sources::take_safetensors_sources(
            &mut self.safetensors_sources,
            &self.source_id_by_file_name,
            source_ids,
        )
    }

    pub fn take_named_source(
        &mut self,
        file_name: &str,
    ) -> Result<ValidatedWeightsFile, ArtifactValidationError> {
        let source_id =
            validated_sources::source_id_for_file_name(&self.source_id_by_file_name, file_name)?;
        validated_sources::take_safetensors_source(
            &mut self.safetensors_sources,
            &self.source_id_by_file_name,
            source_id,
        )
    }
}

impl QwenFormatArtifact for ValidatedQwenArtifactCore {
    fn config(&self) -> &Qwen3_5Config {
        self.config()
    }

    fn vision_config(&self) -> Option<&Qwen3_5VisionConfig> {
        self.vision_config()
    }

    fn supports_image_input(&self) -> bool {
        self.supports_image_input()
    }

    fn model_id(&self) -> &str {
        self.model_id()
    }

    fn max_output_tokens(&self) -> u32 {
        self.max_output_tokens()
    }

    fn tokenizer_bytes(&self) -> Option<&[u8]> {
        self.tokenizer_bytes()
    }

    fn tiktoken_tokenizer_bytes(&self) -> Option<(&[u8], &[u8])> {
        self.tiktoken_tokenizer_bytes()
    }

    fn generation_config_bytes(&self) -> Option<&[u8]> {
        self.generation_config_bytes()
    }
}

#[cfg(feature = "direct-mlx")]
impl QwenVisionSidecarArtifact for ValidatedQwenArtifactCore {
    fn shard_index(&self) -> &Qwen3_5ShardIndex {
        self.shard_index()
    }

    fn source_ids_for_file_names(
        &self,
        file_names: &[String],
    ) -> Result<Vec<TensorSourceId>, ArtifactValidationError> {
        self.source_ids_for_file_names(file_names)
    }

    fn take_safetensors_sources(
        &mut self,
        source_ids: &[TensorSourceId],
    ) -> Result<Vec<ValidatedWeightsFile>, ArtifactValidationError> {
        self.take_safetensors_sources(source_ids)
    }
}
