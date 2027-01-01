//! Manifest-level executable-identity gate that runs before payload transfer.
//!
//! Publication runs full executable discovery only after every byte is transferred and verified,
//! so an artifact that would never be discoverable used to cost a complete multi-gigabyte
//! transfer before failing. This gate reuses the same family classifiers and family-owned rules
//! on bounded fetched metadata to reject artifacts that discovery could never advertise, before
//! a byte is transferred. It is a cheap admission check, not the full publication backstop:
//! deeper family rules that need files on disk still run at publication.

use std::collections::BTreeSet;

use config::{
    FLUX2_KLEIN_MLX_4BIT_TRANSFORMER_INDEX_FILE_NAME, KOKORO_WEIGHTS_FILE_NAME,
    MINIMUM_SERVABLE_CONTEXT_WINDOW_TOKENS, PHONON_DEFAULT_VOICE_FILE_NAME,
    PHONON_TOKENIZER_FILE_NAME, PHONON_WEIGHTS_FILE_NAME, classify_mflux_transformer_index_bytes,
    classify_pipeline_index_bytes, context_window_tokens, is_kokoro_configuration,
    is_phonon_configuration, required_shard_file_names,
};
use serde_json::Value;
use thiserror::Error;

use crate::{HuggingFaceHub, HuggingFaceHubError, HuggingFaceManifest};

/// Diffusers pipelines carry both files; disk discovery classifies `model_index.json` first, and
/// the gate must apply that same precedence or it could reject an executable pipeline.
const PIPELINE_INDEX_FILE_PATH: &str = "model_index.json";
const BONSAI_ANE_MANIFEST_FILE_PATH: &str = "astronomical-ane-model.json";
const CONFIG_FILE_PATH: &str = "config.json";
/// The voice a Kokoro request without one is spoken in; a download without
/// it would offer a different default than the catalog describes.
const KOKORO_DEFAULT_VOICE_FILE_PATH: &str = "voices/af_heart.safetensors";
const QWEN_INDEX_FILE_PATH: &str = "model.safetensors.index.json";
const QWEN_ANE_VISION_MANIFEST_FILE_PATH: &str = "astronomical-ane-vision.json";
const QWEN_ANE_PREFILL_MANIFEST_FILE_PATH: &str = "astronomical-ane-prefill.json";
const QWEN_TOKENIZER_FILE_PATH: &str = "tokenizer.json";
const QWEN_TIKTOKEN_MODEL_FILE_PATH: &str = "tiktoken.model";
const QWEN_TOKENIZER_CONFIG_FILE_PATH: &str = "tokenizer_config.json";
const QWEN_STREAMING_MANIFEST_FILE_PATH: &str = "manifest.json";
const QWEN_STREAMING_RESIDENT_FILE_PATH: &str = "resident.safetensors";
const PRISM_HADAMARD_CONTRACT_FILE_PATH: &str = "hadamard.json";
const PRISM_TOKENIZER_FILE_PATH: &str = "tokenizer.json";
const PRISM_WEIGHTS_FILE_PATH: &str = "model.safetensors";
const PRISM_SHARD_INDEX_FILE_PATH: &str = "model.safetensors.index.json";

/// Why one manifest does not describe an executable artifact.
#[derive(Debug, Error)]
pub enum DownloadExecutablePreflightError {
    #[error("{0}")]
    NotExecutable(String),
    #[error("Hugging Face executable preflight retrieval failed: {0}")]
    Hub(#[from] HuggingFaceHubError),
}

/// Owns the manifest-level executable-identity admission check.
pub struct DownloadExecutablePreflight {
    hub: HuggingFaceHub,
}

impl DownloadExecutablePreflight {
    #[must_use]
    pub fn new(hub: HuggingFaceHub) -> Self {
        Self { hub }
    }

    /// Rejects artifacts that executable discovery could never advertise, before transfer.
    pub async fn validate(
        &self,
        manifest: &HuggingFaceManifest,
    ) -> Result<(), DownloadExecutablePreflightError> {
        let manifest_file_paths = manifest
            .files()
            .iter()
            .map(|manifest_file| manifest_file.relative_path().to_owned())
            .collect::<BTreeSet<_>>();
        if manifest_file_paths.contains(BONSAI_ANE_MANIFEST_FILE_PATH) {
            return self
                .validate_bonsai_ane_artifact(manifest, &manifest_file_paths)
                .await;
        }
        if manifest_file_paths.contains(PIPELINE_INDEX_FILE_PATH) {
            return self.validate_pipeline_artifact(manifest).await;
        }
        self.validate_non_pipeline_artifact(manifest, &manifest_file_paths)
            .await
    }

    /// Artifacts without a pipeline index classify in disk discovery's order:
    /// the 4-bit FLUX.2 Klein transformer index first, then `config.json`.
    async fn validate_non_pipeline_artifact(
        &self,
        manifest: &HuggingFaceManifest,
        manifest_file_paths: &BTreeSet<String>,
    ) -> Result<(), DownloadExecutablePreflightError> {
        let has_quantized_transformer_index =
            manifest_file_paths.contains(FLUX2_KLEIN_MLX_4BIT_TRANSFORMER_INDEX_FILE_NAME);
        if has_quantized_transformer_index && self.transformer_index_classifies(manifest).await? {
            return Ok(());
        }
        if manifest_file_paths.contains(CONFIG_FILE_PATH) {
            return self
                .validate_config_artifact(manifest, manifest_file_paths)
                .await;
        }
        Err(DownloadExecutablePreflightError::NotExecutable(
            unclassifiable_manifest_reason(has_quantized_transformer_index).to_owned(),
        ))
    }

    /// Whether the transformer weight index describes the reviewed 4-bit FLUX.2
    /// Klein 4B build. A document that does not parse is not that build, as on disk.
    async fn transformer_index_classifies(
        &self,
        manifest: &HuggingFaceManifest,
    ) -> Result<bool, DownloadExecutablePreflightError> {
        let transformer_index_bytes = self
            .hub
            .fetch_bounded_repository_file(
                manifest.repository_id(),
                manifest.revision(),
                FLUX2_KLEIN_MLX_4BIT_TRANSFORMER_INDEX_FILE_NAME,
            )
            .await?;
        Ok(matches!(
            classify_mflux_transformer_index_bytes(&transformer_index_bytes),
            Ok(Some(_))
        ))
    }

    async fn validate_bonsai_ane_artifact(
        &self,
        manifest: &HuggingFaceManifest,
        manifest_file_paths: &BTreeSet<String>,
    ) -> Result<(), DownloadExecutablePreflightError> {
        let ane_manifest_bytes = self
            .hub
            .fetch_bounded_repository_file(
                manifest.repository_id(),
                manifest.revision(),
                BONSAI_ANE_MANIFEST_FILE_PATH,
            )
            .await?;
        let ane_document =
            serde_json::from_slice::<Value>(&ane_manifest_bytes).map_err(|source| {
                DownloadExecutablePreflightError::NotExecutable(format!(
                    "astronomical-ane-model.json is not valid JSON: {source}"
                ))
            })?;
        validate_bonsai_ane_manifest_shape(manifest_file_paths, &ane_document)
    }

    /// Pipeline artifacts classify from the index document alone; deeper directory evidence
    /// keeps publication as its backstop.
    async fn validate_pipeline_artifact(
        &self,
        manifest: &HuggingFaceManifest,
    ) -> Result<(), DownloadExecutablePreflightError> {
        let pipeline_index_bytes = self
            .hub
            .fetch_bounded_repository_file(
                manifest.repository_id(),
                manifest.revision(),
                PIPELINE_INDEX_FILE_PATH,
            )
            .await?;
        let classified_family =
            classify_pipeline_index_bytes(&pipeline_index_bytes).map_err(|parse_error| {
                DownloadExecutablePreflightError::NotExecutable(format!(
                    "model_index.json is not a classifiable pipeline document: {parse_error}"
                ))
            })?;
        classified_family.map(|_| ()).ok_or_else(|| {
            DownloadExecutablePreflightError::NotExecutable(
                "model_index.json does not describe a supported text-to-image pipeline".to_owned(),
            )
        })
    }

    async fn validate_config_artifact(
        &self,
        manifest: &HuggingFaceManifest,
        manifest_file_paths: &BTreeSet<String>,
    ) -> Result<(), DownloadExecutablePreflightError> {
        let config_bytes = self
            .hub
            .fetch_bounded_repository_file(
                manifest.repository_id(),
                manifest.revision(),
                CONFIG_FILE_PATH,
            )
            .await?;
        let config_document = serde_json::from_slice::<Value>(&config_bytes).map_err(|source| {
            DownloadExecutablePreflightError::NotExecutable(format!(
                "config.json is not valid JSON: {source}"
            ))
        })?;
        let model_family = config::model_family_of_model_type(
            config_document.get("model_type").and_then(Value::as_str),
        );
        let Some(model_family) = model_family else {
            return validate_speech_manifest_shape(manifest_file_paths, &config_document);
        };
        match model_family {
            config::QWEN3_5_MODEL_FAMILY
            | config::QWEN3_5_MOE_MODEL_FAMILY
            | config::QWEN4_HYBRID_TRANSITIONAL_MODEL_FAMILY => {
                self.validate_qwen3_5_manifest_shape(
                    manifest,
                    manifest_file_paths,
                    &config_document,
                )
                .await
            }
            config::PRISM_HADAMARD_QWEN35_MODEL_FAMILY => {
                validate_prism_hadamard_manifest_shape(manifest_file_paths, &config_document)
            }
            // Every other family's shallow rules need its files on disk, so
            // discovery after the download is its backstop.
            _ => Ok(()),
        }
    }

    /// Applies the family-owned shallow Qwen admission rules against the manifest and fetched
    /// metadata: shard index plus tokenizer must be selected, every mandatory shard must be
    /// selected, and the declared context window must serve at least one user turn.
    async fn validate_qwen3_5_manifest_shape(
        &self,
        manifest: &HuggingFaceManifest,
        manifest_file_paths: &BTreeSet<String>,
        config_document: &Value,
    ) -> Result<(), DownloadExecutablePreflightError> {
        if manifest_file_paths.contains(QWEN_STREAMING_MANIFEST_FILE_PATH) {
            return validate_qwen_atlas_manifest_shape(manifest_file_paths);
        }
        if !manifest_file_paths.contains(QWEN_INDEX_FILE_PATH)
            || !manifest_has_qwen_tokenizer(manifest_file_paths)
        {
            return Err(DownloadExecutablePreflightError::NotExecutable(
                "Qwen3.5 artifacts require a shard index and a tokenizer".to_owned(),
            ));
        }
        if context_window_tokens(config_document) < MINIMUM_SERVABLE_CONTEXT_WINDOW_TOKENS {
            return Err(DownloadExecutablePreflightError::NotExecutable(
                "the declared context window cannot serve a single user turn".to_owned(),
            ));
        }
        let index_bytes = self
            .hub
            .fetch_bounded_repository_file(
                manifest.repository_id(),
                manifest.revision(),
                QWEN_INDEX_FILE_PATH,
            )
            .await?;
        validate_qwen_shard_inventory(manifest_file_paths, &index_bytes)?;
        self.validate_optional_qwen_ane_vision_sidecar(manifest, manifest_file_paths)
            .await?;
        self.validate_optional_qwen_ane_prefill_sidecar(manifest, manifest_file_paths)
            .await
    }

    async fn validate_optional_qwen_ane_prefill_sidecar(
        &self,
        manifest: &HuggingFaceManifest,
        manifest_file_paths: &BTreeSet<String>,
    ) -> Result<(), DownloadExecutablePreflightError> {
        if !manifest_file_paths.contains(QWEN_ANE_PREFILL_MANIFEST_FILE_PATH) {
            return Ok(());
        }
        let ane_prefill_bytes = self
            .hub
            .fetch_bounded_repository_file(
                manifest.repository_id(),
                manifest.revision(),
                QWEN_ANE_PREFILL_MANIFEST_FILE_PATH,
            )
            .await?;
        let ane_prefill_document =
            serde_json::from_slice::<Value>(&ane_prefill_bytes).map_err(|source| {
                DownloadExecutablePreflightError::NotExecutable(format!(
                    "{QWEN_ANE_PREFILL_MANIFEST_FILE_PATH} is not valid JSON: {source}"
                ))
            })?;
        validate_qwen_ane_prefill_sidecar_shape(manifest_file_paths, &ane_prefill_document)
    }

    async fn validate_optional_qwen_ane_vision_sidecar(
        &self,
        manifest: &HuggingFaceManifest,
        manifest_file_paths: &BTreeSet<String>,
    ) -> Result<(), DownloadExecutablePreflightError> {
        if !manifest_file_paths.contains(QWEN_ANE_VISION_MANIFEST_FILE_PATH) {
            return Ok(());
        }
        let ane_vision_bytes = self
            .hub
            .fetch_bounded_repository_file(
                manifest.repository_id(),
                manifest.revision(),
                QWEN_ANE_VISION_MANIFEST_FILE_PATH,
            )
            .await?;
        let ane_vision_document =
            serde_json::from_slice::<Value>(&ane_vision_bytes).map_err(|source| {
                DownloadExecutablePreflightError::NotExecutable(format!(
                    "{QWEN_ANE_VISION_MANIFEST_FILE_PATH} is not valid JSON: {source}"
                ))
            })?;
        validate_qwen_ane_vision_sidecar_shape(manifest_file_paths, &ane_vision_document)
    }
}

fn validate_qwen_atlas_manifest_shape(
    manifest_file_paths: &BTreeSet<String>,
) -> Result<(), DownloadExecutablePreflightError> {
    if !manifest_file_paths.contains(QWEN_STREAMING_RESIDENT_FILE_PATH)
        || !manifest_has_qwen_tokenizer(manifest_file_paths)
    {
        return Err(DownloadExecutablePreflightError::NotExecutable(
            "Expert Atlas models require a resident weight bundle and a tokenizer".to_owned(),
        ));
    }
    Ok(())
}

fn validate_bonsai_ane_manifest_shape(
    manifest_file_paths: &BTreeSet<String>,
    ane_document: &Value,
) -> Result<(), DownloadExecutablePreflightError> {
    let valid_header = ane_document.get("format_version").and_then(Value::as_u64) == Some(1)
        && ane_document.get("architecture").and_then(Value::as_str) == Some("bonsai_ane");
    if !valid_header {
        return Err(DownloadExecutablePreflightError::NotExecutable(
            "astronomical-ane-model.json does not describe a supported pure-ANE bundle".to_owned(),
        ));
    }
    let embed_file = ane_document
        .get("embed_tokens_file")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let head_dir = ane_document
        .get("output_head_file")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !manifest_file_paths.contains(QWEN_TOKENIZER_FILE_PATH)
        || !manifest_file_paths.contains(embed_file)
        || !manifest_contains_directory(manifest_file_paths, head_dir)
    {
        return Err(DownloadExecutablePreflightError::NotExecutable(
            "pure-ANE bundle is missing tokenizer, packed lexicon, or output_head".to_owned(),
        ));
    }
    let Some(chunks) = ane_document.get("chunks").and_then(Value::as_array) else {
        return Err(DownloadExecutablePreflightError::NotExecutable(
            "pure-ANE bundle manifest has no chunks list".to_owned(),
        ));
    };
    if chunks.is_empty() || !all_ane_chunks_present(manifest_file_paths, chunks) {
        return Err(DownloadExecutablePreflightError::NotExecutable(
            "pure-ANE bundle is missing one or more compiled chunk directories".to_owned(),
        ));
    }
    if let Some(vision) = ane_document.get("vision").and_then(Value::as_object) {
        let tower_dir = vision
            .get("vision_tower_file")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let pos_file = vision
            .get("pos_embed_file")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !manifest_contains_directory(manifest_file_paths, tower_dir)
            || !manifest_file_paths.contains(pos_file)
        {
            return Err(DownloadExecutablePreflightError::NotExecutable(
                "pure-ANE bundle declares vision but is missing vision_tower or pos_embed"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

fn manifest_contains_directory(
    manifest_file_paths: &BTreeSet<String>,
    directory_name: &str,
) -> bool {
    if directory_name.is_empty() {
        return false;
    }
    let prefix = format!("{directory_name}/");
    for path in manifest_file_paths {
        if path.starts_with(&prefix) {
            return true;
        }
    }
    false
}

fn all_ane_chunks_present(manifest_file_paths: &BTreeSet<String>, chunks: &[Value]) -> bool {
    for chunk in chunks {
        let Some(file_name) = chunk.get("file_name").and_then(Value::as_str) else {
            return false;
        };
        if !manifest_contains_directory(manifest_file_paths, file_name) {
            return false;
        }
    }
    true
}

fn unclassifiable_manifest_reason(has_quantized_transformer_index: bool) -> &'static str {
    if has_quantized_transformer_index {
        "the transformer weight index does not describe the reviewed 4-bit FLUX.2 Klein 4B build"
    } else {
        "the manifest has neither model_index.json, config.json, nor a 4-bit transformer index, so no model family can classify it"
    }
}

/// A config without a recognized `model_type` may still be a speech model's,
/// which discovery knows by the configuration's sections: its weights and a
/// voice must be selected too, or the download could never speak.
fn validate_speech_manifest_shape(
    manifest_file_paths: &BTreeSet<String>,
    config_document: &Value,
) -> Result<(), DownloadExecutablePreflightError> {
    let required_file_paths: &[&str] = if is_kokoro_configuration(config_document) {
        &[KOKORO_WEIGHTS_FILE_NAME, KOKORO_DEFAULT_VOICE_FILE_PATH]
    } else if is_phonon_configuration(config_document) {
        &[
            PHONON_WEIGHTS_FILE_NAME,
            PHONON_TOKENIZER_FILE_NAME,
            PHONON_DEFAULT_VOICE_FILE_NAME,
        ]
    } else {
        return Err(DownloadExecutablePreflightError::NotExecutable(
            "config.json model_type is not a recognized model family".to_owned(),
        ));
    };
    for required_file_path in required_file_paths {
        if !manifest_file_paths.contains(*required_file_path) {
            return Err(DownloadExecutablePreflightError::NotExecutable(format!(
                "the speech model manifest does not select {required_file_path}"
            )));
        }
    }
    Ok(())
}

/// Applies the family-owned shallow folded-pack admission rules: the Hadamard
/// contract, tokenizer, and single-file weights must all be selected, and the
/// sharded layout the family validator refuses must be caught before download.
fn validate_prism_hadamard_manifest_shape(
    manifest_file_paths: &BTreeSet<String>,
    config_document: &Value,
) -> Result<(), DownloadExecutablePreflightError> {
    if context_window_tokens(config_document) < MINIMUM_SERVABLE_CONTEXT_WINDOW_TOKENS {
        return Err(DownloadExecutablePreflightError::NotExecutable(
            "the declared context window cannot serve a single user turn".to_owned(),
        ));
    }
    for required_file_path in [
        PRISM_HADAMARD_CONTRACT_FILE_PATH,
        PRISM_TOKENIZER_FILE_PATH,
        PRISM_WEIGHTS_FILE_PATH,
    ] {
        if !manifest_file_paths.contains(required_file_path) {
            return Err(DownloadExecutablePreflightError::NotExecutable(format!(
                "folded ternary packs require {required_file_path} in the repository"
            )));
        }
    }
    if manifest_file_paths.contains(PRISM_SHARD_INDEX_FILE_PATH) {
        return Err(DownloadExecutablePreflightError::NotExecutable(
            "folded ternary packs are single-file artifacts; a shard index is not executable"
                .to_owned(),
        ));
    }
    Ok(())
}

fn manifest_has_qwen_tokenizer(manifest_file_paths: &BTreeSet<String>) -> bool {
    manifest_file_paths.contains(QWEN_TOKENIZER_FILE_PATH)
        || (manifest_file_paths.contains(QWEN_TIKTOKEN_MODEL_FILE_PATH)
            && manifest_file_paths.contains(QWEN_TOKENIZER_CONFIG_FILE_PATH))
}

fn validate_qwen_shard_inventory(
    manifest_file_paths: &BTreeSet<String>,
    index_bytes: &[u8],
) -> Result<(), DownloadExecutablePreflightError> {
    let index_document = serde_json::from_slice::<Value>(index_bytes).map_err(|source| {
        DownloadExecutablePreflightError::NotExecutable(format!(
            "model.safetensors.index.json is not valid JSON: {source}"
        ))
    })?;
    let Some(weight_map) = index_document.get("weight_map").and_then(Value::as_object) else {
        return Err(DownloadExecutablePreflightError::NotExecutable(
            "model.safetensors.index.json has no weight_map".to_owned(),
        ));
    };
    for required_shard_file_name in required_shard_file_names(weight_map) {
        if !manifest_file_paths.contains(&required_shard_file_name) {
            return Err(DownloadExecutablePreflightError::NotExecutable(format!(
                "the shard index requires {required_shard_file_name} but the manifest does not select it"
            )));
        }
    }
    Ok(())
}

fn validate_qwen_ane_vision_sidecar_shape(
    manifest_file_paths: &BTreeSet<String>,
    ane_vision_document: &Value,
) -> Result<(), DownloadExecutablePreflightError> {
    if ane_vision_document
        .get("format_version")
        .and_then(Value::as_u64)
        != Some(1)
    {
        return Err(DownloadExecutablePreflightError::NotExecutable(
            "astronomical-ane-vision.json has an unsupported format_version".to_owned(),
        ));
    }
    let pos_file = ane_vision_document
        .get("pos_embed_file")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let package_dir = ane_vision_document
        .get("vision_package_file")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let compiled_dir = ane_vision_document
        .get("compiled_vision_tower_file")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let has_vision_bundle = manifest_contains_directory(manifest_file_paths, package_dir)
        || manifest_contains_directory(manifest_file_paths, compiled_dir);
    if !manifest_file_paths.contains(pos_file) || !has_vision_bundle {
        return Err(DownloadExecutablePreflightError::NotExecutable(
            "hybrid Qwen ANE vision sidecar is missing vision_tower package or pos_embed_file"
                .to_owned(),
        ));
    }
    Ok(())
}

fn validate_qwen_ane_prefill_sidecar_shape(
    manifest_file_paths: &BTreeSet<String>,
    ane_prefill_document: &Value,
) -> Result<(), DownloadExecutablePreflightError> {
    if ane_prefill_document
        .get("format_version")
        .and_then(Value::as_u64)
        != Some(1)
    {
        return Err(DownloadExecutablePreflightError::NotExecutable(
            "astronomical-ane-prefill.json has an unsupported format_version".to_owned(),
        ));
    }
    // Accept any non-empty subset of supported ANE prefill slices (`mixer_out`
    // thermal offload, `shared_expert` + `attn_gate` parallel prefill, or
    // `attn_in`), validating that every declared slice's Core ML bundle exists
    // in the remote manifest (#3698).
    const SLICE_KEYS: [&str; 4] = ["mixer_out", "shared_expert", "attn_gate", "attn_in"];
    let mut declared_slice_count = 0usize;
    for slice_key in SLICE_KEYS {
        let Some(slice_object) = ane_prefill_document
            .get(slice_key)
            .and_then(Value::as_object)
        else {
            continue;
        };
        declared_slice_count += 1;
        let package_dir = slice_object
            .get("package_file")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let compiled_dir = slice_object
            .get("compiled_package_file")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let has_bundle = manifest_contains_directory(manifest_file_paths, package_dir)
            || manifest_contains_directory(manifest_file_paths, compiled_dir);
        if !has_bundle {
            return Err(DownloadExecutablePreflightError::NotExecutable(format!(
                "hybrid Qwen ANE prefill sidecar is missing {slice_key} package"
            )));
        }
    }
    if declared_slice_count == 0 {
        return Err(DownloadExecutablePreflightError::NotExecutable(
            "astronomical-ane-prefill.json must declare at least one ANE prefill slice".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "executable_preflight_tests.rs"]
mod tests;
