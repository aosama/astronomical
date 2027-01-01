//! Validation for folded ternary packs (`prism_hadamard_qwen35`): a Qwen 3.5
//! architecture text model whose projections are stored as 2-bit affine
//! weights in a Hadamard-rotated basis in one `model.safetensors` with a
//! `hadamard.json` sign table beside it.

use std::collections::HashMap;
use std::path::Path;

#[cfg(feature = "direct-mlx")]
use artifact_validation::ValidatedWeightsFile;
use artifact_validation::{
    ArtifactValidationError, RequiredFileProfile, ValidatedRequiredFile,
    ValidatedSafetensorsSource, ensure_model_directory_exists, hugging_face_snapshot_model_id,
    validate_required_file, validate_required_files,
};
use engine_core::expert_paging::SafetensorsHeader;
use prism_hadamard::artifacts::{
    FoldedPackValidationError, FoldedPackValidator, PACK_HADAMARD_FILE_NAME,
    PACK_WEIGHTS_FILE_NAME, derive_revision_from_config_bytes,
};
use prism_hadamard::hadamard::HadamardContract;
use qwen_format::artifacts::{
    Qwen3_5ArtifactError, Qwen3_5ShardIndex, ValidatedQwenArtifactCore,
    build_index_tensor_inventory, qwen3_5_language_tensor_profiles, source_id_by_file_name,
};
use qwen_format::configuration::{Qwen3_5Config, Qwen3_5ConfigError};
use qwen_format::vision::Qwen3_5VisionConfig;
#[cfg(feature = "direct-mlx")]
use qwen_format::vision::qwen3_5_vision_tensor_profiles_for_model;
use thiserror::Error;

const FOLDED_TERNARY_MODEL_TYPE: &str = "prism_hadamard_qwen35";
const SHARED_CORE_MODEL_TYPE: &str = "qwen3_5";
const SHARED_CORE_ARCHITECTURE: &str = "Qwen3_5ForConditionalGeneration";
const MAXIMUM_CONFIG_BYTES: u64 = 4 * 1024 * 1024;
const MODULE_SIGNS_SUFFIX: &str = ".signs";
const FOLDED_PACK_ONLY_KEYS: [&str; 6] = [
    "modules",
    "hadamard_config",
    "requires_runtime",
    "components",
    "tensor_namespace",
    "tied_output",
];

/// Validated ownership of a folded ternary pack (`prism_hadamard_qwen35`).
#[derive(Debug)]
pub struct ValidatedPrismTernaryArtifact {
    core: ValidatedQwenArtifactCore,
    hadamard_contract: HadamardContract,
}

qwen_format::impl_deref_qwen_artifact_core!(ValidatedPrismTernaryArtifact);

impl ValidatedPrismTernaryArtifact {
    #[must_use]
    pub const fn hadamard_contract(&self) -> &HadamardContract {
        &self.hadamard_contract
    }

    #[must_use]
    pub const fn as_format_artifact(&self) -> &ValidatedQwenArtifactCore {
        &self.core
    }

    #[cfg(feature = "direct-mlx")]
    pub fn take_single_weights_file(
        &mut self,
    ) -> Result<ValidatedWeightsFile, ArtifactValidationError> {
        self.core.take_named_source(PACK_WEIGHTS_FILE_NAME)
    }
}

/// Validates a folded ternary pack directory before any native GPU allocation.
#[derive(Debug, Default)]
pub struct PrismTernaryArtifactValidator;

impl PrismTernaryArtifactValidator {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    pub fn validate(
        self,
        model_directory: impl AsRef<Path>,
        max_output_tokens: u32,
    ) -> Result<ValidatedPrismTernaryArtifact, PrismTernaryArtifactValidationError> {
        validate_folded_ternary_pack(model_directory.as_ref(), max_output_tokens)
    }
}

fn validate_folded_ternary_pack(
    model_directory: &Path,
    max_output_tokens: u32,
) -> Result<ValidatedPrismTernaryArtifact, PrismTernaryArtifactValidationError> {
    ensure_model_directory_exists(model_directory)?;
    let folded_pack = FoldedPackValidator::new()
        .validate(model_directory, max_output_tokens)
        .map_err(folded_pack_refusal)?;
    let required_files = collect_required_files(model_directory)?;
    let config_bytes = required_files
        .get("config.json")
        .and_then(ValidatedRequiredFile::captured_bytes)
        .ok_or_else(|| ArtifactValidationError::ProfileMissingRequiredFile {
            file_name: "config.json".to_owned(),
        })?;
    let revision = derive_revision_from_config_bytes(config_bytes);
    let shared_config_bytes = shared_core_config_bytes(config_bytes)?;
    let mut config = Qwen3_5Config::from_json_bytes(&shared_config_bytes)?;
    let vision_config = Qwen3_5VisionConfig::from_optional_json_bytes(&shared_config_bytes)?;
    let (weights_header, weights_file_bytes) = read_weights_header(model_directory)?;
    let shard_index = synthesize_shard_index(&weights_header, weights_file_bytes, &mut config)?;
    let has_validated_vision_tower = !shard_index
        .vision_tensor_name_to_shard_file_name()
        .is_empty()
        && vision_config.is_some();
    let tensor_inventory = build_index_tensor_inventory(&shard_index)?;
    let source_ids = source_id_by_file_name(&shard_index)?;
    let safetensors_sources = validate_single_source(
        model_directory,
        &shard_index,
        &tensor_inventory,
        &source_ids,
        &config,
        vision_config.as_ref(),
    )?;
    let total_payload_bytes = indexed_payload_bytes(&weights_header);
    let model_id = model_id_for_directory(model_directory);
    Ok(ValidatedPrismTernaryArtifact {
        core: ValidatedQwenArtifactCore {
            total_payload_bytes,
            model_id,
            revision,
            max_output_tokens,
            has_validated_vision_tower,
            source_id_by_file_name: source_ids,
            safetensors_sources,
            tensor_inventory,
            shard_index,
            required_files,
            vision_config,
            config,
        },
        hadamard_contract: folded_pack.into_hadamard_contract(),
    })
}

/// Returns whether `model_directory`'s `config.json` declares `prism_hadamard_qwen35`.
pub fn declares_folded_ternary_pack(model_directory: &Path) -> bool {
    let config_path = model_directory.join("config.json");
    let Ok(metadata) = std::fs::metadata(&config_path) else {
        return false;
    };
    if metadata.len() > MAXIMUM_CONFIG_BYTES {
        return false;
    }
    let Ok(bytes) = std::fs::read(&config_path) else {
        return false;
    };
    serde_json::from_slice::<serde_json::Value>(&bytes)
        .ok()
        .and_then(|value| value.get("model_type")?.as_str().map(str::to_owned))
        .as_deref()
        == Some(FOLDED_TERNARY_MODEL_TYPE)
}

/// Translates a folded pack's `config.json` into the underlying Qwen 3.5 shape
/// config without the pack-only metadata keys.
pub fn shared_core_config_bytes(
    config_bytes: &[u8],
) -> Result<Vec<u8>, PrismTernaryArtifactValidationError> {
    let mut document: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(config_bytes).map_err(|parse_error| {
            folded_pack_error(format!(
                "the folded pack's config.json is not an object: {parse_error}"
            ))
        })?;
    let base_model_type = document
        .get("base_model_type")
        .and_then(serde_json::Value::as_str);
    if base_model_type != Some(SHARED_CORE_MODEL_TYPE) {
        return Err(folded_pack_error(format!(
            "a folded ternary pack must extend `{SHARED_CORE_MODEL_TYPE}`, not {base_model_type:?}"
        )));
    }
    for key in FOLDED_PACK_ONLY_KEYS {
        document.remove(key);
    }
    document.insert("model_type".to_owned(), SHARED_CORE_MODEL_TYPE.into());
    document.insert(
        "architectures".to_owned(),
        serde_json::json!([SHARED_CORE_ARCHITECTURE]),
    );
    serde_json::to_vec(&document).map_err(|err| folded_pack_error(err.to_string()))
}

fn collect_required_files(
    model_directory: &Path,
) -> Result<HashMap<String, ValidatedRequiredFile>, PrismTernaryArtifactValidationError> {
    let mut profiles = vec![
        required_file("config.json"),
        required_file(PACK_HADAMARD_FILE_NAME),
        required_file("tokenizer.json"),
        required_file(PACK_WEIGHTS_FILE_NAME),
    ];
    if model_directory.join("generation_config.json").is_file() {
        profiles.push(required_file("generation_config.json"));
    }
    Ok(validate_required_files(model_directory, &profiles)?)
}

fn read_weights_header(
    model_directory: &Path,
) -> Result<(SafetensorsHeader, u64), PrismTernaryArtifactValidationError> {
    let weights_path = model_directory.join(PACK_WEIGHTS_FILE_NAME);
    let header = engine_core::expert_paging::parse_safetensors_header(&weights_path)
        .map_err(|err| folded_pack_error(format!("its weights file header is invalid: {err}")))?;
    let file_bytes = std::fs::metadata(&weights_path)
        .map_err(|err| folded_pack_error(format!("its weights file cannot be read: {err}")))?
        .len();
    Ok((header, file_bytes))
}

fn synthesize_shard_index(
    weights_header: &SafetensorsHeader,
    weights_file_bytes: u64,
    config: &mut Qwen3_5Config,
) -> Result<Qwen3_5ShardIndex, PrismTernaryArtifactValidationError> {
    let mut weight_map = serde_json::Map::new();
    for entry in &weights_header.tensor_entries {
        if is_indexed_tensor(&entry.tensor_name) {
            weight_map.insert(entry.tensor_name.clone(), PACK_WEIGHTS_FILE_NAME.into());
        }
    }
    let index_bytes = serde_json::to_vec(&serde_json::json!({
        "metadata": { "total_size": weights_file_bytes },
        "weight_map": weight_map,
    }))
    .map_err(|err| folded_pack_error(err.to_string()))?;
    let canonical_names =
        Qwen3_5ShardIndex::extract_language_and_vision_tensor_names_from_json(&index_bytes)?;
    config.resolve_unquantized_modules_from_shard_index(&canonical_names);
    let language_profiles = qwen3_5_language_tensor_profiles(config)?;
    Ok(Qwen3_5ShardIndex::from_json_bytes(
        &index_bytes,
        &language_profiles,
    )?)
}

fn validate_single_source(
    model_directory: &Path,
    shard_index: &Qwen3_5ShardIndex,
    inventory: &artifact_validation::TensorInventory,
    source_ids: &std::collections::BTreeMap<String, artifact_validation::TensorSourceId>,
    config: &Qwen3_5Config,
    vision_config: Option<&Qwen3_5VisionConfig>,
) -> Result<
    HashMap<artifact_validation::TensorSourceId, ValidatedSafetensorsSource>,
    PrismTernaryArtifactValidationError,
> {
    let source_id = source_ids
        .get(PACK_WEIGHTS_FILE_NAME)
        .copied()
        .ok_or_else(|| ArtifactValidationError::ProfileMissingRequiredFile {
            file_name: PACK_WEIGHTS_FILE_NAME.to_owned(),
        })?;
    let mut profiles = qwen3_5_language_tensor_profiles(config)?;
    if let Some(vision_config) = vision_config
        && !shard_index
            .vision_tensor_name_to_shard_file_name()
            .is_empty()
    {
        #[cfg(feature = "direct-mlx")]
        profiles.extend(qwen3_5_vision_tensor_profiles_for_model(
            vision_config,
            config,
        )?);
        #[cfg(not(feature = "direct-mlx"))]
        profiles.extend(qwen_format::vision::qwen3_5_vision_tensor_profiles(
            vision_config,
        ));
    }
    let file_entry =
        validate_required_file(model_directory, &required_file(PACK_WEIGHTS_FILE_NAME))?;
    let source = ValidatedSafetensorsSource::parse(source_id, file_entry)?;
    source.validate_inventory_profiles_leaving_out(inventory, &profiles, is_left_out_of_index)?;
    let mut safetensors_sources = HashMap::new();
    safetensors_sources.insert(source_id, source);
    Ok(safetensors_sources)
}

fn is_indexed_tensor(tensor_name: &str) -> bool {
    !tensor_name.ends_with(MODULE_SIGNS_SUFFIX)
}

fn is_left_out_of_index(tensor_name: &str) -> bool {
    !is_indexed_tensor(tensor_name)
}

fn indexed_payload_bytes(header: &SafetensorsHeader) -> u64 {
    header
        .tensor_entries
        .iter()
        .filter(|entry| is_indexed_tensor(&entry.tensor_name))
        .map(|entry| entry.data_end_offset - entry.data_start_offset)
        .sum()
}

fn model_id_for_directory(model_directory: &Path) -> String {
    hugging_face_snapshot_model_id(model_directory).unwrap_or_else(|| {
        model_directory
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "unknown".to_owned())
    })
}

fn required_file(file_name: &str) -> RequiredFileProfile {
    RequiredFileProfile {
        file_name: file_name.to_owned(),
        size_bytes: 0,
    }
}

fn folded_pack_refusal(error: FoldedPackValidationError) -> PrismTernaryArtifactValidationError {
    folded_pack_error(format!("the folded ternary pack is invalid: {error}"))
}

fn folded_pack_error(description: String) -> PrismTernaryArtifactValidationError {
    ArtifactValidationError::InvalidFoldedTernaryPack { description }.into()
}

/// Errors returned while validating a folded ternary pack.
#[derive(Debug, Error)]
pub enum PrismTernaryArtifactValidationError {
    #[error("Prism ternary file or safetensors validation failed: {0}")]
    Artifact(#[from] ArtifactValidationError),
    #[error("Prism ternary config validation failed: {0}")]
    Config(#[from] Qwen3_5ConfigError),
    #[error("Prism ternary shard-index validation failed: {0}")]
    ShardIndex(#[from] Qwen3_5ArtifactError),
}

impl PrismTernaryArtifactValidationError {
    #[must_use]
    pub fn public_failure_reason(&self) -> String {
        match self {
            Self::Artifact(error) => error.public_failure_reason(),
            Self::Config(error) => format!("Prism ternary config validation failed: {error}"),
            Self::ShardIndex(error) => {
                format!("Prism ternary shard-index validation failed: {error}")
            }
        }
    }
}

#[cfg(test)]
#[path = "folded_ternary_artifact_tests.rs"]
mod folded_ternary_artifact_tests;
