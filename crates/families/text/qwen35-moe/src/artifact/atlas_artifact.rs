//! Expert Atlas artifact validation for `qwen3_5_moe` resident+record bundles.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use artifact_validation::{
    ArtifactValidationError, ValidatedRequiredFile, ValidatedSafetensorsSource,
    derive_revision_from_config_bytes, hugging_face_snapshot_model_id, validate_required_file,
    validate_required_files,
};
use engine_core::expert_paging::{SafetensorsHeader, parse_safetensors_header};
use expert_atlas::{AtlasManifest, RESIDENT_BUNDLE_FILE_NAME, VISION_BUNDLE_FILE_NAME};
use qwen_format::artifacts::{
    Qwen3_5ShardIndex, ValidatedQwenArtifactCore, build_index_tensor_inventory,
    captured_required_bytes, has_validated_vision_tower, qwen3_5_language_tensor_profiles,
    required_file_profile, source_id_by_file_name,
};
use qwen_format::configuration::Qwen3_5Config;
use qwen_format::vision::{Qwen3_5VisionConfig, vision_tensor_spec};

use qwen_format::artifacts::sharded_validation::{
    AtlasBundleFiles, register_optional_optiq_metadata, synthesize_atlas_shard_index,
    validate_optional_optiq_metadata,
};

use super::moe_artifact::{
    MAXIMUM_OPTIQ_METADATA_BYTES, Qwen35MoeArtifactValidationError, ValidatedQwen35MoeArtifact,
    parse_and_verify_moe_config,
};

pub(super) fn validate_moe_atlas_artifact(
    model_directory: &Path,
    max_output_tokens: u32,
) -> Result<ValidatedQwen35MoeArtifact, Qwen35MoeArtifactValidationError> {
    let required_files = collect_atlas_files(model_directory)?;
    let config_bytes = captured_required_bytes(&required_files, "config.json")?;
    let revision = derive_revision_from_config_bytes(config_bytes);
    let mut config = parse_and_verify_moe_config(config_bytes)?;
    validate_optional_optiq_metadata::<Qwen35MoeArtifactValidationError>(
        &required_files,
        &config,
        MAXIMUM_OPTIQ_METADATA_BYTES,
    )?;
    let vision_config = Qwen3_5VisionConfig::from_optional_json_bytes(config_bytes)?;
    let manifest = read_and_check_atlas_manifest(model_directory)?;
    let (resident_header, vision_header) = parse_bundle_headers(model_directory, &vision_config)?;
    let bundles = AtlasBundleFiles::new(
        RESIDENT_BUNDLE_FILE_NAME,
        VISION_BUNDLE_FILE_NAME,
        &resident_header,
        vision_header.as_ref(),
    );
    let shard_index = synthesize_atlas_shard_index::<Qwen35MoeArtifactValidationError>(
        model_directory,
        bundles,
        &mut config,
    )?;
    let core = build_atlas_core(
        model_directory,
        config,
        vision_config,
        required_files,
        shard_index,
        &manifest,
        revision,
        max_output_tokens,
    )?;
    Ok(ValidatedQwen35MoeArtifact {
        core,
        expert_atlas: Some(manifest),
    })
}

fn collect_atlas_files(
    model_directory: &Path,
) -> Result<HashMap<String, ValidatedRequiredFile>, Qwen35MoeArtifactValidationError> {
    let mut profiles = vec![
        required_file_profile("config.json"),
        required_file_profile("manifest.json"),
        required_file_profile("tokenizer.json"),
        required_file_profile(RESIDENT_BUNDLE_FILE_NAME),
    ];
    if model_directory.join("generation_config.json").is_file() {
        profiles.push(required_file_profile("generation_config.json"));
    }
    register_optional_optiq_metadata(&mut profiles, model_directory);
    Ok(validate_required_files(model_directory, &profiles)?)
}

fn read_and_check_atlas_manifest(
    model_directory: &Path,
) -> Result<AtlasManifest, Qwen35MoeArtifactValidationError> {
    let manifest = AtlasManifest::read_from_directory(model_directory).map_err(|err| {
        ArtifactValidationError::InvalidAtlasManifest {
            description: err.to_string(),
        }
    })?;
    for declared in manifest.resident_files.iter().chain(&manifest.expert_files) {
        let actual_size = std::fs::metadata(model_directory.join(&declared.file_name))
            .map_err(|source| ArtifactValidationError::AtlasDeclaredFileMissing {
                file_name: declared.file_name.clone(),
                source,
            })?
            .len();
        if actual_size != declared.expected_file_byte_count {
            return Err(ArtifactValidationError::AtlasDeclaredFileSize {
                file_name: declared.file_name.clone(),
                expected_bytes: declared.expected_file_byte_count,
                actual_bytes: actual_size,
            }
            .into());
        }
    }
    Ok(manifest)
}

fn parse_bundle_headers(
    model_directory: &Path,
    vision_config: &Option<Qwen3_5VisionConfig>,
) -> Result<(SafetensorsHeader, Option<SafetensorsHeader>), Qwen35MoeArtifactValidationError> {
    let resident_header =
        parse_safetensors_header(&model_directory.join(RESIDENT_BUNDLE_FILE_NAME))
            .map_err(|source| ArtifactValidationError::InvalidResidentBundle { source })?;
    let vision_path = model_directory.join(VISION_BUNDLE_FILE_NAME);
    if vision_config.is_some() && !vision_path.is_file() {
        return Err(ArtifactValidationError::AtlasDeclaredFileMissing {
            file_name: VISION_BUNDLE_FILE_NAME.to_owned(),
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "model declares vision tower without an Atlas vision bundle",
            ),
        }
        .into());
    }
    let vision_header = if vision_path.is_file() {
        Some(
            parse_safetensors_header(&vision_path)
                .map_err(|source| ArtifactValidationError::InvalidResidentBundle { source })?,
        )
    } else {
        None
    };
    Ok((resident_header, vision_header))
}

#[allow(clippy::too_many_arguments)]
fn build_atlas_core(
    model_directory: &Path,
    config: Qwen3_5Config,
    vision_config: Option<Qwen3_5VisionConfig>,
    required_files: HashMap<String, ValidatedRequiredFile>,
    shard_index: Qwen3_5ShardIndex,
    manifest: &AtlasManifest,
    revision: String,
    max_output_tokens: u32,
) -> Result<ValidatedQwenArtifactCore, Qwen35MoeArtifactValidationError> {
    let has_vision = has_validated_vision_tower(&shard_index, vision_config.as_ref());
    let mut inventory = build_index_tensor_inventory(&shard_index)?;
    let lang_profiles = qwen3_5_language_tensor_profiles(&config)?;
    let sparse_names: BTreeSet<String> = lang_profiles
        .iter()
        .filter(|profile| profile.name.contains(".mlp.switch_mlp."))
        .map(|profile| profile.name.clone())
        .collect();
    inventory.remove_canonical_names(&sparse_names);
    let mut recognized = lang_profiles;
    if let Some(vision_cfg) = vision_config.as_ref() {
        recognized.extend(
            vision_tensor_spec::qwen3_5_vision_tensor_profiles_for_model(vision_cfg, &config)?,
        );
    }
    let source_ids = source_id_by_file_name(&shard_index)?;
    let mut sources = HashMap::new();
    let mut payload_bytes = 0_u64;
    for (file_name, source_id) in &source_ids {
        let required = validate_required_file(model_directory, &required_file_profile(file_name))?;
        let source = ValidatedSafetensorsSource::parse(*source_id, required)?;
        source.validate_required_inventory_profiles(&inventory, &recognized)?;
        payload_bytes = payload_bytes
            .checked_add(source.payload_bytes())
            .ok_or(ArtifactValidationError::TensorPayloadSizeOverflow)?;
        sources.insert(*source_id, source);
    }
    let expert_bytes = manifest
        .expert_layers
        .iter()
        .try_fold(0_u64, |total, layer| {
            layer
                .record_byte_count
                .checked_mul(layer.expert_count as u64)
                .and_then(|layer_bytes| total.checked_add(layer_bytes))
        })
        .ok_or(ArtifactValidationError::TensorPayloadSizeOverflow)?;
    Ok(ValidatedQwenArtifactCore {
        config,
        vision_config,
        required_files,
        shard_index,
        tensor_inventory: inventory,
        safetensors_sources: sources,
        source_id_by_file_name: source_ids,
        total_payload_bytes: payload_bytes
            .checked_add(expert_bytes)
            .ok_or(ArtifactValidationError::TensorPayloadSizeOverflow)?,
        has_validated_vision_tower: has_vision,
        model_id: hugging_face_snapshot_model_id(model_directory).unwrap_or_else(|| {
            model_directory
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| "unknown".to_owned())
        }),
        revision,
        max_output_tokens,
    })
}
