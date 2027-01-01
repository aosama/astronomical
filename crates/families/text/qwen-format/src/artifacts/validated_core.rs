//! Shared core validated artifact fields and SafeTensors source-handoff
//! implementations reused across Qwen-family validated artifacts.

use std::collections::{BTreeMap, HashMap};
use std::os::unix::fs::FileExt;
use std::path::Path;

#[cfg(feature = "direct-mlx")]
use artifact_validation::ValidatedStoredTensorRange;
use artifact_validation::{
    ArtifactValidationError, RequiredFileProfile, TensorInventory, TensorProfile,
    TensorSemanticRole, TensorSourceId, ValidatedRequiredFile, ValidatedSafetensorsSource,
    ValidatedWeightsFile, validate_required_file,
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
        impl $artifact_type {
            #[must_use]
            pub const fn as_format_artifact(
                &self,
            ) -> &$crate::artifacts::ValidatedQwenArtifactCore {
                &self.core
            }
        }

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

/// Declares the standard zero-sized Qwen-family artifact validator wrapper
/// with `new()` and `validate(model_directory, max_output_tokens)`.
#[macro_export]
macro_rules! define_qwen_artifact_validator {
    (
        validator = $validator_type:ident,
        artifact = $artifact_type:ty,
        error = $error_type:ty,
        validate_fn = $validate_fn:path,
        doc = $doc:literal
    ) => {
        $crate::define_qwen_artifact_validator!(
            $validator_type,
            $artifact_type,
            $error_type,
            $validate_fn,
            $doc
        );
    };
    ($validator_type:ident, $artifact_type:ty, $error_type:ty, $validate_fn:path, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Default)]
        pub struct $validator_type;

        impl $validator_type {
            #[must_use]
            pub const fn new() -> Self {
                Self
            }

            pub fn validate(
                self,
                model_directory: impl AsRef<std::path::Path>,
                max_output_tokens: u32,
            ) -> Result<$artifact_type, $error_type> {
                $validate_fn(model_directory.as_ref(), max_output_tokens)
            }
        }
    };
}

/// Common validated metadata and SafeTensors ownership shared by Qwen-family
/// artifacts (e.g. `qwen35-dense`, `prism-ternary` folded packs, `qwen-core`).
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
    /// Builds tensor inventory, validates every safetensors shard referenced
    /// by `shard_index`, derives `model_id`, and returns the assembled core.
    #[allow(clippy::too_many_arguments)]
    pub fn build_from_validated_shards(
        model_directory: &Path,
        config: Qwen3_5Config,
        vision_config: Option<Qwen3_5VisionConfig>,
        required_files: HashMap<String, ValidatedRequiredFile>,
        shard_index: Qwen3_5ShardIndex,
        recognized_profiles: &[TensorProfile],
        has_validated_vision_tower: bool,
        revision: String,
        max_output_tokens: u32,
    ) -> Result<Self, ArtifactValidationError> {
        let tensor_inventory = super::build_index_tensor_inventory(&shard_index)?;
        let source_id_by_file_name = super::source_id_by_file_name(&shard_index)?;
        let (safetensors_sources, total_payload_bytes) = validate_qwen_shard_sources(
            model_directory,
            &source_id_by_file_name,
            &tensor_inventory,
            recognized_profiles,
        )?;
        let model_id = artifact_validation::model_id_from_directory(model_directory);
        Ok(Self {
            config,
            vision_config,
            required_files,
            shard_index,
            tensor_inventory,
            safetensors_sources,
            source_id_by_file_name,
            total_payload_bytes,
            has_validated_vision_tower,
            model_id,
            revision,
            max_output_tokens,
        })
    }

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

/// Builds a `RequiredFileProfile` whose size is discovered from disk.
#[must_use]
pub fn required_file_profile(file_name: &str) -> RequiredFileProfile {
    RequiredFileProfile {
        file_name: file_name.to_owned(),
        size_bytes: 0,
    }
}

/// Returns captured bytes for a required metadata file or a missing-file error.
pub fn captured_required_bytes<'files>(
    required_files: &'files HashMap<String, ValidatedRequiredFile>,
    file_name: &str,
) -> Result<&'files [u8], ArtifactValidationError> {
    required_files
        .get(file_name)
        .and_then(ValidatedRequiredFile::captured_bytes)
        .ok_or_else(|| ArtifactValidationError::ProfileMissingRequiredFile {
            file_name: file_name.to_owned(),
        })
}

/// Reads an uncaptured validated required file (such as a large safetensors
/// index JSON) via positional reads bounded by `maximum_size_bytes`.
pub fn read_validated_required_file_bytes(
    required_file: &ValidatedRequiredFile,
    maximum_size_bytes: usize,
) -> Result<Vec<u8>, ArtifactValidationError> {
    let file_size = usize::try_from(required_file.size_bytes()).map_err(|_| {
        ArtifactValidationError::CapturedRequiredFileTooLarge {
            file_name: required_file.file_name().to_owned(),
            actual_size_bytes: required_file.size_bytes(),
            maximum_size_bytes: maximum_size_bytes as u64,
        }
    })?;
    if file_size > maximum_size_bytes {
        return Err(ArtifactValidationError::CapturedRequiredFileTooLarge {
            file_name: required_file.file_name().to_owned(),
            actual_size_bytes: required_file.size_bytes(),
            maximum_size_bytes: maximum_size_bytes as u64,
        });
    }
    let mut file_bytes = vec![0_u8; file_size];
    let mut completed_bytes = 0_usize;
    while completed_bytes < file_bytes.len() {
        let bytes_read = required_file
            .file()
            .read_at(&mut file_bytes[completed_bytes..], completed_bytes as u64)
            .map_err(
                |source| ArtifactValidationError::ReadRequiredFileForStructuralValidation {
                    file_name: required_file.file_name().to_owned(),
                    source,
                },
            )?;
        if bytes_read == 0 {
            return Err(
                ArtifactValidationError::ReadRequiredFileForStructuralValidation {
                    file_name: required_file.file_name().to_owned(),
                    source: std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "validated required file ended before its expected size",
                    ),
                },
            );
        }
        completed_bytes += bytes_read;
    }
    Ok(file_bytes)
}

/// Validates every safetensors shard referenced by `source_id_by_file_name`
/// against `tensor_inventory` and `recognized_profiles`.
pub fn validate_qwen_shard_sources(
    model_directory: &Path,
    source_id_by_file_name: &BTreeMap<String, TensorSourceId>,
    tensor_inventory: &TensorInventory,
    recognized_profiles: &[TensorProfile],
) -> Result<(HashMap<TensorSourceId, ValidatedSafetensorsSource>, u64), ArtifactValidationError> {
    let mut safetensors_sources = HashMap::new();
    let mut total_payload_bytes = 0_u64;
    for (file_name, source_id) in source_id_by_file_name {
        let file_entry =
            validate_required_file(model_directory, &required_file_profile(file_name))?;
        let source = ValidatedSafetensorsSource::parse(*source_id, file_entry)?;
        source.validate_required_inventory_profiles(tensor_inventory, recognized_profiles)?;
        total_payload_bytes = total_payload_bytes
            .checked_add(source.payload_bytes())
            .ok_or(ArtifactValidationError::TensorPayloadSizeOverflow)?;
        safetensors_sources.insert(*source_id, source);
    }
    Ok((safetensors_sources, total_payload_bytes))
}

/// Resolves unquantized modules from `index_bytes`, builds language tensor
/// profiles, and parses the validated [`Qwen3_5ShardIndex`].
pub fn parse_qwen_shard_index(
    index_bytes: &[u8],
    config: &mut Qwen3_5Config,
) -> Result<(Vec<TensorProfile>, Qwen3_5ShardIndex), super::Qwen3_5ArtifactError> {
    let canonical_names =
        Qwen3_5ShardIndex::extract_language_and_vision_tensor_names_from_json(index_bytes)?;
    config.resolve_unquantized_modules_from_shard_index(&canonical_names);
    let language_profiles = super::qwen3_5_language_tensor_profiles(config)?;
    let shard_index = Qwen3_5ShardIndex::from_json_bytes(index_bytes, &language_profiles)?;
    Ok((language_profiles, shard_index))
}

/// Validates required metadata files for a sharded Qwen checkpoint:
/// `config.json`, `model.safetensors.index.json`, either `tokenizer.json` or
/// `tiktoken.model` + `tokenizer_config.json`, any caller-supplied optional
/// profiles, and `generation_config.json` when present.
pub fn validate_sharded_qwen_required_files(
    model_directory: &Path,
    extra_profiles: &[RequiredFileProfile],
) -> Result<HashMap<String, ValidatedRequiredFile>, ArtifactValidationError> {
    let mut profiles = vec![
        required_file_profile("config.json"),
        required_file_profile("model.safetensors.index.json"),
    ];
    if model_directory.join("tokenizer.json").is_file() {
        profiles.push(required_file_profile("tokenizer.json"));
    } else if model_directory.join("tiktoken.model").is_file()
        && model_directory.join("tokenizer_config.json").is_file()
    {
        profiles.push(required_file_profile("tiktoken.model"));
        profiles.push(required_file_profile("tokenizer_config.json"));
    } else {
        profiles.push(required_file_profile("tokenizer.json"));
    }
    profiles.extend_from_slice(extra_profiles);
    validate_required_files_with_optional_generation_config(model_directory, profiles)
}

/// Validates required metadata files, appending `generation_config.json` when
/// present in `model_directory`.
pub fn validate_required_files_with_optional_generation_config(
    model_directory: &Path,
    mut profiles: Vec<RequiredFileProfile>,
) -> Result<HashMap<String, ValidatedRequiredFile>, ArtifactValidationError> {
    if model_directory.join("generation_config.json").is_file() {
        profiles.push(required_file_profile("generation_config.json"));
    }
    artifact_validation::validate_required_files(model_directory, &profiles)
}

/// Returns whether a validated vision tower is present in both config and
/// shard index.
#[must_use]
pub fn has_validated_vision_tower(
    shard_index: &Qwen3_5ShardIndex,
    vision_config: Option<&Qwen3_5VisionConfig>,
) -> bool {
    !shard_index
        .vision_tensor_name_to_shard_file_name()
        .is_empty()
        && vision_config.is_some()
}

/// Returns whether `model_directory/config.json` fits within
/// `maximum_config_bytes` and declares `expected_model_type`.
#[must_use]
pub fn directory_declares_model_type(
    model_directory: &Path,
    expected_model_type: &str,
    maximum_config_bytes: u64,
) -> bool {
    let config_path = model_directory.join("config.json");
    let Ok(metadata) = std::fs::metadata(&config_path) else {
        return false;
    };
    if metadata.len() > maximum_config_bytes {
        return false;
    }
    let Ok(bytes) = std::fs::read(&config_path) else {
        return false;
    };
    serde_json::from_slice::<serde_json::Value>(&bytes)
        .ok()
        .and_then(|value| value.get("model_type")?.as_str().map(str::to_owned))
        .as_deref()
        == Some(expected_model_type)
}

/// Extends `language_profiles` with vision tensor profiles when the shard
/// index includes a validated vision tower.
pub fn collect_qwen_recognized_profiles(
    language_profiles: &[TensorProfile],
    vision_config: Option<&Qwen3_5VisionConfig>,
    config: &Qwen3_5Config,
    has_validated_vision_tower: bool,
) -> Result<Vec<TensorProfile>, super::Qwen3_5ArtifactError> {
    let mut recognized = language_profiles.to_vec();
    if has_validated_vision_tower && let Some(vision_config) = vision_config {
        #[cfg(feature = "direct-mlx")]
        recognized.extend(crate::vision::qwen3_5_vision_tensor_profiles_for_model(
            vision_config,
            config,
        )?);
        #[cfg(not(feature = "direct-mlx"))]
        {
            let _ = config;
            recognized.extend(crate::vision::qwen3_5_vision_tensor_profiles(vision_config));
        }
    }
    Ok(recognized)
}
