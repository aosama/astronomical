use crate::artifact_validation::TensorSemanticRole;
#[cfg(feature = "direct-mlx")]
use crate::artifact_validation::{ArtifactValidationError, TensorSourceId, ValidatedWeightsFile};

use artifact_validation::qwen_ane_manifests::{
    ValidatedQwenAnePrefillSidecar, ValidatedQwenAneVisionSidecar,
};
use qwen_format::artifacts::ValidatedQwenArtifactCore;

#[cfg(feature = "direct-mlx")]
use super::Qwen3_5ShardIndex;

/// Descriptor-backed validated ownership of the complete Qwen3.5 artifact.
#[derive(Debug)]
pub struct ValidatedQwen3_5Artifact {
    pub(super) core: ValidatedQwenArtifactCore,
    pub(super) has_separate_vision_sidecar: bool,
    /// Pre-baked Apple Neural Engine vision tower sidecar when this artifact
    /// offloads `vision_tower` to the ANE instead of storing BF16 vision
    /// tensors in MLX safetensors shards (issue #3660).
    pub(super) ane_vision_sidecar: Option<ValidatedQwenAneVisionSidecar>,
    /// Pre-baked Apple Neural Engine text-prefill sidecar (`Mixer OUT`, etc.)
    /// when shipped beside intact GPU safetensors (issue #3661).
    pub(super) ane_prefill_sidecar: Option<ValidatedQwenAnePrefillSidecar>,
    /// Where an Expert Atlas model keeps its routed experts; `None` for a
    /// stock safetensors checkpoint.
    pub(super) expert_atlas: Option<expert_atlas::AtlasManifest>,
}

qwen_format::impl_deref_qwen_artifact_core!(ValidatedQwen3_5Artifact);

impl ValidatedQwen3_5Artifact {
    /// The Atlas manifest when this model keeps its routed experts in Atlas
    /// layer files rather than in its shards.
    #[must_use]
    pub const fn expert_atlas(&self) -> Option<&expert_atlas::AtlasManifest> {
        self.expert_atlas.as_ref()
    }

    #[must_use]
    pub const fn has_separate_vision_sidecar(&self) -> bool {
        self.has_separate_vision_sidecar
    }

    /// Pre-baked Apple Neural Engine vision tower sidecar, when present.
    #[must_use]
    pub const fn ane_vision_sidecar(&self) -> Option<&ValidatedQwenAneVisionSidecar> {
        self.ane_vision_sidecar.as_ref()
    }

    /// Pre-baked Apple Neural Engine text-prefill sidecar, when present (#3661).
    #[must_use]
    pub const fn ane_prefill_sidecar(&self) -> Option<&ValidatedQwenAnePrefillSidecar> {
        self.ane_prefill_sidecar.as_ref()
    }

    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.core.shard_index.shard_count()
    }

    /// Bytes of every tensor the text model binds: what loading the whole
    /// text model places in memory, and what startup placement compares with
    /// the limit.
    #[must_use]
    pub fn text_weight_payload_bytes(&self) -> Option<u64> {
        self.core
            .payload_bytes_for_semantic_role(TensorSemanticRole::Target)
    }

    /// Bytes of every target text tensor that actually occupies GPU/unified
    /// memory when the model is held whole: excludes SSD-read n-gram table
    /// shards (`ple.ple_embedding.ngram_embedding.shards.*`), lazy vision
    /// tensors, and auxiliary/MTP tensors so startup placement matches true
    /// resident memory (#2918).
    #[must_use]
    pub fn resident_text_weight_payload_bytes(&self) -> Option<u64> {
        qwen_format::artifacts::validated_sources::payload_bytes_for_role(
            &self.core.tensor_inventory,
            &self.core.safetensors_sources,
            TensorSemanticRole::Target,
            |name| !super::qwen4_exp_tensor_spec::is_ngram_table_shard_tensor_name(name),
        )
    }
}

impl qwen_format::artifacts::QwenFormatArtifact for ValidatedQwen3_5Artifact {
    fn config(&self) -> &qwen_format::configuration::Qwen3_5Config {
        self.core.config()
    }

    fn vision_config(&self) -> Option<&qwen_format::vision::Qwen3_5VisionConfig> {
        self.core.vision_config()
    }

    fn supports_image_input(&self) -> bool {
        self.core.supports_image_input()
    }

    fn model_id(&self) -> &str {
        self.core.model_id()
    }

    fn max_output_tokens(&self) -> u32 {
        self.core.max_output_tokens()
    }

    fn tokenizer_bytes(&self) -> Option<&[u8]> {
        self.core.tokenizer_bytes()
    }

    fn tiktoken_tokenizer_bytes(&self) -> Option<(&[u8], &[u8])> {
        self.core.tiktoken_tokenizer_bytes()
    }

    fn generation_config_bytes(&self) -> Option<&[u8]> {
        self.core.generation_config_bytes()
    }

    fn max_vision_pixel_budget(&self) -> Option<u64> {
        self.ane_vision_sidecar()
            .map(|sidecar| sidecar.manifest.max_pixel_budget())
    }
}

#[cfg(feature = "direct-mlx")]
impl qwen_format::artifacts::QwenVisionSidecarArtifact for ValidatedQwen3_5Artifact {
    fn shard_index(&self) -> &Qwen3_5ShardIndex {
        self.core.shard_index()
    }

    fn source_ids_for_file_names(
        &self,
        file_names: &[String],
    ) -> Result<Vec<TensorSourceId>, ArtifactValidationError> {
        self.core.source_ids_for_file_names(file_names)
    }

    fn take_safetensors_sources(
        &mut self,
        source_ids: &[TensorSourceId],
    ) -> Result<Vec<ValidatedWeightsFile>, ArtifactValidationError> {
        self.core.take_safetensors_sources(source_ids)
    }
}
