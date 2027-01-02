//! How discovery recognizes an Inkling 2 folder and what it lists for it.

use std::fs;
use std::path::Path;

use artifact_validation::qwen_ane_manifests::QwenAneVisionManifest;

use crate::{
    ChatModelCapabilities, DiscoveredModel, ModelCapabilities, ModelFamily, ModelFamilyDescription,
    ModelKind, provenance_or_config_revision,
};

/// The family name discovery and the worker share.
pub const INKLING2_MODEL_FAMILY: ModelFamily = ModelFamily::named("inkling2_loop");

/// What the engine serves for this family today. Discovery advertises from
/// this table and the engine refuses requests from it, so the model list
/// and the engine cannot disagree. A capability turns on here in the change
/// that serves it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inkling2Capabilities {
    pub reasoning: bool,
    pub tool_calls: bool,
    pub images: bool,
}

pub const INKLING2_CAPABILITIES: Inkling2Capabilities = Inkling2Capabilities {
    reasoning: true,
    tool_calls: true,
    images: true,
};

/// How discovery recognizes and reads a folder of this family.
pub const INKLING2_FAMILY_DESCRIPTION: ModelFamilyDescription =
    ModelFamilyDescription::recognized_by_model_type(
        INKLING2_MODEL_FAMILY,
        ModelKind::Chat,
        recognizes_inkling2_model_type,
        discover_inkling2_model,
    );

/// True only for `inkling2_loop`. A neighbouring name is a different model.
#[must_use]
pub fn recognizes_inkling2_model_type(model_type: Option<&str>) -> bool {
    model_type == Some("inkling2_loop")
}

/// Projects an Inkling 2 folder into the neutral discovery contract. A pack
/// the engine cannot serve is still listed; loading it says why.
pub fn discover_inkling2_model(model_directory: &Path, model_id: &str) -> Option<DiscoveredModel> {
    let config_bytes = fs::read(model_directory.join("config.json")).ok()?;
    let config_value: serde_json::Value = serde_json::from_slice(&config_bytes).ok()?;
    if !model_directory
        .join("model.safetensors.index.json")
        .is_file()
        || !model_directory.join("tokenizer.json").is_file()
    {
        return None;
    }
    let (provider_model_id, base_revision) =
        provenance_or_config_revision(model_directory, &config_bytes);
    let (revision, ane_vision_bytes, has_ane_vision) =
        resolve_ane_vision_sidecar(model_directory, base_revision);
    let context_window = pack_context_length(&config_value)?;
    Some(DiscoveredModel {
        model_id: model_id.to_owned(),
        provider_model_id,
        model_family: INKLING2_MODEL_FAMILY,
        revision,
        model_directory: model_directory.to_path_buf(),
        capabilities: ModelCapabilities::Chat(ChatModelCapabilities {
            context_window,
            max_input_tokens: context_window - 1,
            max_output_tokens: u32::from(u16::MAX),
            supports_vision: supports_inkling2_vision(&config_value, has_ane_vision),
            supports_reasoning: INKLING2_CAPABILITIES.reasoning,
            supports_tool_calls: INKLING2_CAPABILITIES.tool_calls,
            reasoning_efforts: Vec::new(),
            default_reasoning_effort: None,
        }),
        license: None,
        model_size_bytes: model_weight_bytes(model_directory).saturating_add(ane_vision_bytes),
    })
}

fn resolve_ane_vision_sidecar(
    model_directory: &Path,
    base_revision: String,
) -> (String, u64, bool) {
    match QwenAneVisionManifest::read_optional_from_directory(model_directory)
        .ok()
        .flatten()
    {
        Some(sidecar) => (
            QwenAneVisionManifest::revision_with_manifest_digest(
                &base_revision,
                &sidecar.manifest_sha256,
            ),
            sidecar.sidecar_payload_bytes,
            true,
        ),
        None => (base_revision, 0, false),
    }
}

fn supports_inkling2_vision(config_value: &serde_json::Value, has_ane_vision: bool) -> bool {
    INKLING2_CAPABILITIES.images && (has_vision_tower(config_value) || has_ane_vision)
}

/// The bytes of the pack's weight files, which is what a person waits for
/// and what the model holds in memory.
fn model_weight_bytes(model_directory: &Path) -> u64 {
    weight_file_sizes(model_directory).iter().sum()
}

/// The size of each weight file in the pack's folder.
#[must_use]
pub fn weight_file_sizes(model_directory: &Path) -> Vec<u64> {
    let Ok(directory_entries) = fs::read_dir(model_directory) else {
        return Vec::new();
    };
    let mut weight_file_sizes = Vec::new();
    for directory_entry in directory_entries.flatten() {
        let file_path = directory_entry.path();
        if file_path
            .extension()
            .is_none_or(|extension| extension != "safetensors")
        {
            continue;
        }
        if let Ok(file_metadata) = fs::metadata(&file_path) {
            weight_file_sizes.push(file_metadata.len());
        }
    }
    weight_file_sizes
}

/// The revision the pack records for itself, read the way discovery reads
/// it, so the engine and the catalog name one revision.
#[must_use]
pub fn pack_revision(model_directory: &Path) -> String {
    let config_bytes = fs::read(model_directory.join("config.json")).unwrap_or_default();
    let base_revision = provenance_or_config_revision(model_directory, &config_bytes).1;
    resolve_ane_vision_sidecar(model_directory, base_revision).0
}

/// Whether the pack carries a vision tower: a text-only pack takes no
/// pictures, whatever the family serves.
fn has_vision_tower(config_value: &serde_json::Value) -> bool {
    config_value
        .get("vision_config")
        .is_some_and(serde_json::Value::is_object)
}

/// The context length the pack states for itself, when it is one a request
/// could use.
fn pack_context_length(config_value: &serde_json::Value) -> Option<u32> {
    config_value
        .get("text_config")
        .and_then(|text_config| text_config.get("model_max_length"))
        .and_then(serde_json::Value::as_u64)
        .and_then(|model_max_length| u32::try_from(model_max_length).ok())
        .filter(|model_max_length| *model_max_length > 1)
}

#[cfg(test)]
#[path = "family_description_tests.rs"]
mod family_description_tests;
