use std::collections::{BTreeMap, HashMap};

#[cfg(feature = "direct-mlx")]
use crate::artifact_validation::ValidatedStoredTensorRange;
use crate::artifact_validation::{
    ArtifactValidationError, TensorInventory, TensorSemanticRole, TensorSourceId,
    ValidatedRequiredFile, ValidatedSafetensorsSource, ValidatedWeightsFile,
};

use model_discovery::families::qwen35::{
    ValidatedQwenAnePrefillSidecar, ValidatedQwenAneVisionSidecar,
};

use super::{Qwen3_5Config, Qwen3_5ShardIndex, Qwen3_5VisionConfig};

/// Descriptor-backed validated ownership of the complete Qwen3.5 artifact.
#[derive(Debug)]
pub struct ValidatedQwen3_5Artifact {
    pub(super) config: Qwen3_5Config,
    pub(super) vision_config: Option<Qwen3_5VisionConfig>,
    pub(super) required_files: HashMap<String, ValidatedRequiredFile>,
    pub(super) shard_index: Qwen3_5ShardIndex,
    pub(super) total_payload_bytes: u64,
    pub(super) has_separate_vision_sidecar: bool,
    pub(super) has_validated_vision_tower: bool,
    /// Pre-baked Apple Neural Engine vision tower sidecar when this artifact
    /// offloads `vision_tower` to the ANE instead of storing BF16 vision
    /// tensors in MLX safetensors shards (issue #3660).
    pub(super) ane_vision_sidecar: Option<ValidatedQwenAneVisionSidecar>,
    /// Pre-baked Apple Neural Engine text-prefill sidecar (`Mixer OUT`, etc.)
    /// when shipped beside intact GPU safetensors (issue #3661).
    pub(super) ane_prefill_sidecar: Option<ValidatedQwenAnePrefillSidecar>,
    pub(super) tensor_inventory: TensorInventory,
    pub(super) safetensors_sources: HashMap<TensorSourceId, ValidatedSafetensorsSource>,
    pub(super) source_id_by_file_name: BTreeMap<String, TensorSourceId>,
    pub(super) model_id: String,
    pub(super) revision: String,
    pub(super) max_output_tokens: u32,
    /// Where an Expert Atlas model keeps its routed experts; `None` for a
    /// stock safetensors checkpoint.
    pub(super) expert_atlas: Option<expert_atlas::AtlasManifest>,
    /// A folded ternary pack's rotation contract: which modules are stored
    /// in the rotated basis and the sign table of each input width. `None`
    /// for every other checkpoint.
    pub(super) hadamard_contract: Option<crate::prism_hadamard_qwen35::hadamard::HadamardContract>,
}

impl ValidatedQwen3_5Artifact {
    #[must_use]
    pub const fn config(&self) -> &Qwen3_5Config {
        &self.config
    }
    #[must_use]
    pub const fn vision_config(&self) -> Option<&Qwen3_5VisionConfig> {
        self.vision_config.as_ref()
    }
    #[must_use]
    pub const fn supports_image_input(&self) -> bool {
        self.has_validated_vision_tower
    }
    /// The Atlas manifest when this model keeps its routed experts in Atlas
    /// layer files rather than in its shards.
    #[must_use]
    pub const fn expert_atlas(&self) -> Option<&expert_atlas::AtlasManifest> {
        self.expert_atlas.as_ref()
    }
    /// A folded ternary pack's rotation contract, when this is one.
    #[must_use]
    pub const fn hadamard_contract(
        &self,
    ) -> Option<&crate::prism_hadamard_qwen35::hadamard::HadamardContract> {
        self.hadamard_contract.as_ref()
    }
    #[must_use]
    pub const fn shard_index(&self) -> &Qwen3_5ShardIndex {
        &self.shard_index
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
    pub const fn tensor_inventory(&self) -> &TensorInventory {
        &self.tensor_inventory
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
    pub fn shard_count(&self) -> usize {
        self.shard_index.shard_count()
    }
    #[must_use]
    pub const fn total_payload_bytes(&self) -> u64 {
        self.total_payload_bytes
    }
    /// Bytes of every tensor the text model binds: what loading the whole
    /// text model places in memory, and what startup placement compares with
    /// the limit.
    ///
    /// The vision tower is left out because it is bound lazily and holds
    /// memory only while an image request encodes, and auxiliary tensors
    /// because the runtime never binds them. Reads the validated headers, so
    /// it answers `None`, never an undercount, when the engine has already
    /// taken a source or a header lacks a declared tensor.
    #[must_use]
    pub fn text_weight_payload_bytes(&self) -> Option<u64> {
        self.payload_bytes_for_semantic_role(TensorSemanticRole::Target)
    }

    /// Bytes of every target text tensor that actually occupies GPU/unified
    /// memory when the model is held whole: excludes SSD-read n-gram table
    /// shards (`ple.ple_embedding.ngram_embedding.shards.*`), lazy vision
    /// tensors, and auxiliary/MTP tensors so startup placement matches true
    /// resident memory (#2918).
    #[must_use]
    pub fn resident_text_weight_payload_bytes(&self) -> Option<u64> {
        let mut resident_payload_bytes = 0_u64;
        for tensor_location in self.tensor_inventory.locations() {
            if tensor_location.semantic_role() != TensorSemanticRole::Target {
                continue;
            }
            if super::qwen4_exp_tensor_spec::is_ngram_table_shard_tensor_name(
                tensor_location.canonical_name(),
            ) {
                continue;
            }
            let tensor_payload_bytes = self
                .safetensors_sources
                .get(&tensor_location.source_id())?
                .stored_tensor_payload_bytes(tensor_location.stored_name())?;
            resident_payload_bytes = resident_payload_bytes.saturating_add(tensor_payload_bytes);
        }
        Some(resident_payload_bytes)
    }

    /// Bytes of every validated tensor with `semantic_role`, or `None` when a
    /// source was already taken or a header lacks a declared tensor.
    #[must_use]
    pub fn payload_bytes_for_semantic_role(
        &self,
        semantic_role: TensorSemanticRole,
    ) -> Option<u64> {
        let mut role_payload_bytes = 0_u64;
        for tensor_location in self.tensor_inventory.locations() {
            if tensor_location.semantic_role() != semantic_role {
                continue;
            }
            let tensor_payload_bytes = self
                .safetensors_sources
                .get(&tensor_location.source_id())?
                .stored_tensor_payload_bytes(tensor_location.stored_name())?;
            role_payload_bytes = role_payload_bytes.saturating_add(tensor_payload_bytes);
        }
        Some(role_payload_bytes)
    }
    /// The validated absolute byte range of one canonical tensor and the
    /// source holding it, for readers that fetch part of a tensor later; they
    /// duplicate the source's descriptor before the engine takes it.
    #[cfg(feature = "direct-mlx")]
    pub fn tensor_file_range(
        &self,
        canonical_name: &str,
    ) -> Option<(ValidatedStoredTensorRange<'_>, &ValidatedSafetensorsSource)> {
        let tensor_location = self.tensor_inventory.location(canonical_name)?;
        let safetensors_source = self.safetensors_sources.get(&tensor_location.source_id())?;
        let tensor_file_range =
            safetensors_source.stored_tensor_file_range(tensor_location.stored_name())?;
        Some((tensor_file_range, safetensors_source))
    }

    #[must_use]
    pub fn tokenizer_bytes(&self) -> Option<&[u8]> {
        self.required_files
            .get("tokenizer.json")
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
    pub fn generation_config_bytes(&self) -> Option<&[u8]> {
        self.required_files
            .get("generation_config.json")
            .and_then(ValidatedRequiredFile::captured_bytes)
    }
    /// Resolves validated source IDs once while architecture-specific file groupings are intact.
    #[doc(hidden)]
    pub fn source_ids_for_file_names(
        &self,
        file_names: &[String],
    ) -> Result<Vec<TensorSourceId>, ArtifactValidationError> {
        file_names
            .iter()
            .map(|file_name| self.source_id_for_file_name(file_name))
            .collect()
    }

    /// Resolves one architecture declaration to the opaque source used by all later transfers.
    #[doc(hidden)]
    pub fn source_id_for_file_name(
        &self,
        file_name: &str,
    ) -> Result<TensorSourceId, ArtifactValidationError> {
        self.source_id_by_file_name
            .get(file_name)
            .copied()
            .ok_or_else(|| ArtifactValidationError::ProfileMissingRequiredFile {
                file_name: file_name.to_owned(),
            })
    }

    /// Transfers each already-open SafeTensors owner exactly once by opaque validated identity.
    #[doc(hidden)]
    pub fn take_safetensors_sources(
        &mut self,
        source_ids: &[TensorSourceId],
    ) -> Result<Vec<ValidatedWeightsFile>, ArtifactValidationError> {
        source_ids
            .iter()
            .map(|source_id| self.take_safetensors_source(*source_id))
            .collect()
    }

    /// Transfers one source without reopening a model-directory path or reparsing its header.
    #[doc(hidden)]
    pub fn take_safetensors_source(
        &mut self,
        source_id: TensorSourceId,
    ) -> Result<ValidatedWeightsFile, ArtifactValidationError> {
        let source = self.safetensors_sources.remove(&source_id).ok_or_else(|| {
            let file_name = self
                .source_id_by_file_name
                .iter()
                .find_map(|(file_name, candidate_source_id)| {
                    (*candidate_source_id == source_id).then(|| file_name.clone())
                })
                .unwrap_or_else(|| "unresolved SafeTensors source".to_owned());
            ArtifactValidationError::ProfileMissingRequiredFile { file_name }
        })?;
        source.into_validated_weights_file()
    }
}

impl qwen_format::artifacts::QwenFormatArtifact for ValidatedQwen3_5Artifact {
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

    fn max_vision_pixel_budget(&self) -> Option<u64> {
        self.ane_vision_sidecar()
            .map(|sidecar| sidecar.manifest.max_pixel_budget())
    }
}

#[cfg(feature = "direct-mlx")]
impl qwen_format::artifacts::QwenVisionSidecarArtifact for ValidatedQwen3_5Artifact {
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
