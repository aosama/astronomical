//! Shared sharded Qwen checkpoint validation pipeline reused by isolated
//! Qwen 3.5 family crates (`qwen35-dense`, `qwen35-moe`).

use std::collections::HashMap;
use std::path::Path;

use artifact_validation::{
    ArtifactValidationError, RequiredFileProfile, TensorProfile, ValidatedRequiredFile,
    derive_revision_from_config_bytes, ensure_model_directory_exists,
};

use super::{
    MAXIMUM_INDEX_BYTES, Qwen3_5ArtifactError, Qwen3_5ShardIndex, ValidatedQwenArtifactCore,
    captured_required_bytes, collect_qwen_recognized_profiles, has_validated_vision_tower,
    parse_qwen_shard_index, read_validated_required_file_bytes,
    validate_sharded_qwen_required_files,
};
use crate::configuration::{Qwen3_5Config, Qwen3_5ConfigError};
use crate::vision::Qwen3_5VisionConfig;

/// Reads and parses `model.safetensors.index.json` from `required_files`,
/// resolving unquantized module overrides on `config`.
pub fn read_qwen_shard_index_from_required_files(
    required_files: &HashMap<String, ValidatedRequiredFile>,
    config: &mut Qwen3_5Config,
) -> Result<(Vec<TensorProfile>, Qwen3_5ShardIndex), QwenShardedValidationError> {
    let index_file = required_files
        .get("model.safetensors.index.json")
        .ok_or_else(|| ArtifactValidationError::ProfileMissingRequiredFile {
            file_name: "model.safetensors.index.json".to_owned(),
        })?;
    let index_bytes = read_validated_required_file_bytes(index_file, MAXIMUM_INDEX_BYTES)?;
    Ok(parse_qwen_shard_index(&index_bytes, config)?)
}

/// Errors produced by [`validate_sharded_qwen_artifact_core`] before a family
/// maps them to its own error type.
#[derive(Debug)]
pub enum QwenShardedValidationError {
    Artifact(ArtifactValidationError),
    Config(Qwen3_5ConfigError),
    ShardIndex(Qwen3_5ArtifactError),
}

impl From<ArtifactValidationError> for QwenShardedValidationError {
    fn from(error: ArtifactValidationError) -> Self {
        Self::Artifact(error)
    }
}

impl From<Qwen3_5ConfigError> for QwenShardedValidationError {
    fn from(error: Qwen3_5ConfigError) -> Self {
        Self::Config(error)
    }
}

impl From<Qwen3_5ArtifactError> for QwenShardedValidationError {
    fn from(error: Qwen3_5ArtifactError) -> Self {
        Self::ShardIndex(error)
    }
}

/// Runs the shared sharded Qwen validation sequence: directory check, required
/// metadata files, `config.json` parsing/guard, shard index validation, vision
/// tower recognition, and safetensors source verification.
pub fn validate_sharded_qwen_artifact_core<E>(
    model_directory: &Path,
    max_output_tokens: u32,
    extra_profiles: &[RequiredFileProfile],
    parse_and_check_config: impl FnOnce(
        &[u8],
        &HashMap<String, ValidatedRequiredFile>,
    ) -> Result<Qwen3_5Config, E>,
) -> Result<ValidatedQwenArtifactCore, E>
where
    E: From<ArtifactValidationError> + From<Qwen3_5ConfigError> + From<Qwen3_5ArtifactError>,
{
    ensure_model_directory_exists(model_directory)?;
    let required_files = validate_sharded_qwen_required_files(model_directory, extra_profiles)?;
    let config_bytes = captured_required_bytes(&required_files, "config.json")?;
    let revision = derive_revision_from_config_bytes(config_bytes);
    let mut config = parse_and_check_config(config_bytes, &required_files)?;
    let vision_config = Qwen3_5VisionConfig::from_optional_json_bytes(config_bytes)?;
    let (language_profiles, shard_index) =
        read_qwen_shard_index_from_required_files(&required_files, &mut config).map_err(
            |error| match error {
                QwenShardedValidationError::Artifact(err) => E::from(err),
                QwenShardedValidationError::Config(err) => E::from(err),
                QwenShardedValidationError::ShardIndex(err) => E::from(err),
            },
        )?;
    let has_vision = has_validated_vision_tower(&shard_index, vision_config.as_ref());
    let recognized_profiles = collect_qwen_recognized_profiles(
        &language_profiles,
        vision_config.as_ref(),
        &config,
        has_vision,
    )?;
    Ok(ValidatedQwenArtifactCore::build_from_validated_shards(
        model_directory,
        config,
        vision_config,
        required_files,
        shard_index,
        &recognized_profiles,
        has_vision,
        revision,
        max_output_tokens,
    )?)
}

/// Registers optional OptiQ metadata (`optiq/metadata.json` or legacy root
/// name) on `required_file_profiles` when present in `model_directory`.
pub fn register_optional_optiq_metadata(
    required_file_profiles: &mut Vec<RequiredFileProfile>,
    model_directory: &Path,
) {
    if let Some(metadata_path) =
        crate::quantizations::producers::optiq::metadata_location::resolve_optiq_metadata_relative_path(
            model_directory,
        )
    {
        required_file_profiles.push(super::required_file_profile(metadata_path));
    }
}

/// Validates optional OptiQ metadata against `config` when present in
/// `required_files`.
pub fn validate_optional_optiq_metadata<E>(
    required_files: &HashMap<String, ValidatedRequiredFile>,
    config: &Qwen3_5Config,
    maximum_bytes: usize,
) -> Result<(), E>
where
    E: From<ArtifactValidationError> + From<super::OptiQMetadataError>,
{
    use crate::quantizations::producers::optiq::metadata_location::{
        LEGACY_OPTIQ_METADATA_RELATIVE_PATH, OPTIQ_METADATA_RELATIVE_PATH,
    };
    for metadata_path in [
        OPTIQ_METADATA_RELATIVE_PATH,
        LEGACY_OPTIQ_METADATA_RELATIVE_PATH,
    ] {
        let Some(metadata_file) = required_files.get(metadata_path) else {
            continue;
        };
        let metadata_bytes = read_validated_required_file_bytes(metadata_file, maximum_bytes)?;
        super::OptiQMetadata::from_json_bytes(&metadata_bytes)?.validate_against_config(config)?;
        return Ok(());
    }
    Ok(())
}

/// Resident and optional vision safetensors bundles used to synthesize an
/// Expert Atlas shard index.
pub struct AtlasBundleFiles<'atlas> {
    pub resident_file_name: &'atlas str,
    pub vision_file_name: &'atlas str,
    pub resident_header: &'atlas engine_core::expert_paging::SafetensorsHeader,
    pub vision_header: Option<&'atlas engine_core::expert_paging::SafetensorsHeader>,
}

impl<'atlas> AtlasBundleFiles<'atlas> {
    #[must_use]
    pub const fn new(
        resident_file_name: &'atlas str,
        vision_file_name: &'atlas str,
        resident_header: &'atlas engine_core::expert_paging::SafetensorsHeader,
        vision_header: Option<&'atlas engine_core::expert_paging::SafetensorsHeader>,
    ) -> Self {
        Self {
            resident_file_name,
            vision_file_name,
            resident_header,
            vision_header,
        }
    }
}

/// Synthesizes the standard shard-index document for an Expert Atlas model
/// from its resident/vision safetensors headers and reviewed tensor profiles.
pub fn synthesize_atlas_shard_index<E>(
    model_directory: &Path,
    bundles: AtlasBundleFiles<'_>,
    config: &mut Qwen3_5Config,
) -> Result<Qwen3_5ShardIndex, E>
where
    E: From<ArtifactValidationError> + From<Qwen3_5ConfigError> + From<Qwen3_5ArtifactError>,
{
    let weight_map = build_atlas_weight_map::<E>(&bundles, config)?;
    let total_size = sum_atlas_bundle_bytes::<E>(model_directory, &bundles)?;
    let document = serde_json::json!({
        "metadata": { "total_size": total_size },
        "weight_map": serde_json::Value::Object(weight_map),
    });
    let index_bytes = serde_json::to_vec(&document).map_err(|source| {
        ArtifactValidationError::InvalidAtlasManifest {
            description: source.to_string(),
        }
    })?;
    let (_, shard_index) = parse_qwen_shard_index(&index_bytes, config)?;
    Ok(shard_index)
}

fn build_atlas_weight_map<E>(
    bundles: &AtlasBundleFiles<'_>,
    config: &Qwen3_5Config,
) -> Result<serde_json::Map<String, serde_json::Value>, E>
where
    E: From<Qwen3_5ArtifactError>,
{
    let mut weight_map = serde_json::Map::new();
    for entry in &bundles.resident_header.tensor_entries {
        weight_map.insert(
            entry.tensor_name.clone(),
            serde_json::Value::String(bundles.resident_file_name.to_owned()),
        );
    }
    for profile in super::qwen3_5_language_tensor_profiles(config)? {
        if profile.name.contains(".mlp.switch_mlp.") {
            weight_map.entry(profile.name).or_insert_with(|| {
                serde_json::Value::String(bundles.resident_file_name.to_owned())
            });
        }
    }
    if let Some(vision_header) = bundles.vision_header {
        for entry in &vision_header.tensor_entries {
            weight_map.insert(
                entry.tensor_name.clone(),
                serde_json::Value::String(bundles.vision_file_name.to_owned()),
            );
        }
    }
    Ok(weight_map)
}

fn sum_atlas_bundle_bytes<E>(
    model_directory: &Path,
    bundles: &AtlasBundleFiles<'_>,
) -> Result<u64, E>
where
    E: From<ArtifactValidationError>,
{
    let mut total_size = 0_u64;
    for bundle_name in [bundles.resident_file_name, bundles.vision_file_name] {
        let bundle_path = model_directory.join(bundle_name);
        if bundle_path.is_file() {
            let size = std::fs::metadata(&bundle_path)
                .map_err(|source| ArtifactValidationError::AtlasDeclaredFileMissing {
                    file_name: bundle_name.to_owned(),
                    source,
                })?
                .len();
            total_size = total_size
                .checked_add(size)
                .ok_or(ArtifactValidationError::TensorPayloadSizeOverflow)?;
        }
    }
    Ok(total_size)
}

/// Defines a family-specific artifact validation error wrapping
/// `ArtifactValidationError`, `Qwen3_5ConfigError`, `Qwen3_5ArtifactError`,
/// and any extra family-specific variants.
#[macro_export]
macro_rules! define_qwen_artifact_validation_error {
    (
        $(#[$meta:meta])*
        pub enum $name:ident {
            $family_label:literal,
            mismatch => $mismatch_variant:ident : $mismatch_msg:literal
            $(
                , $(#[$vmeta:meta])*
                $extra_variant:ident ($extra_ty:ty) => $extra_msg:literal
            )*
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug)]
        pub enum $name {
            Artifact(artifact_validation::ArtifactValidationError),
            Config($crate::configuration::Qwen3_5ConfigError),
            ShardIndex($crate::artifacts::Qwen3_5ArtifactError),
            $(
                $(#[$vmeta])*
                $extra_variant($extra_ty),
            )*
            $mismatch_variant,
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                match self {
                    Self::Artifact(error) => {
                        write!(formatter, "{} file or safetensors validation failed: {error}", $family_label)
                    }
                    Self::Config(error) => {
                        write!(formatter, "{} config validation failed: {error}", $family_label)
                    }
                    Self::ShardIndex(error) => {
                        write!(formatter, "{} shard-index validation failed: {error}", $family_label)
                    }
                    $(
                        Self::$extra_variant(error) => {
                            write!(formatter, "{} {}: {error}", $family_label, $extra_msg)
                        }
                    )*
                    Self::$mismatch_variant => write!(formatter, "{}", $mismatch_msg),
                }
            }
        }

        impl std::error::Error for $name {}

        impl From<artifact_validation::ArtifactValidationError> for $name {
            fn from(error: artifact_validation::ArtifactValidationError) -> Self {
                Self::Artifact(error)
            }
        }

        impl From<$crate::configuration::Qwen3_5ConfigError> for $name {
            fn from(error: $crate::configuration::Qwen3_5ConfigError) -> Self {
                Self::Config(error)
            }
        }

        impl From<$crate::artifacts::Qwen3_5ArtifactError> for $name {
            fn from(error: $crate::artifacts::Qwen3_5ArtifactError) -> Self {
                Self::ShardIndex(error)
            }
        }

        $(
            impl From<$extra_ty> for $name {
                fn from(error: $extra_ty) -> Self {
                    Self::$extra_variant(error)
                }
            }
        )*

        impl $name {
            #[must_use]
            pub fn public_failure_reason(&self) -> String {
                match self {
                    Self::Artifact(error) => error.public_failure_reason(),
                    other => other.to_string(),
                }
            }
        }
    };
}
