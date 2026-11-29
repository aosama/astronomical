//! How discovery recognizes an Inkling 2 Mini folder. Registration in the
//! family list waits until the text engine can serve the folder.

use std::fs;
use std::path::Path;

use model_discovery::{
    ChatModelCapabilities, DiscoveredModel, ModelCapabilities, ModelFamily, ModelFamilyDescription,
    ModelKind, provenance_or_config_revision,
};

use crate::visit_table::parsed_loop;

/// The family name discovery and the worker share.
pub const INKLING2_MODEL_FAMILY: ModelFamily = ModelFamily::named("inkling2_loop");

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

/// Projects an Inkling 2 Mini directory into the neutral discovery contract.
pub fn discover_inkling2_model(model_directory: &Path, model_id: &str) -> Option<DiscoveredModel> {
    let config_bytes = fs::read(model_directory.join("config.json")).ok()?;
    let config_value: serde_json::Value = serde_json::from_slice(&config_bytes).ok()?;
    if parsed_loop(&config_value).is_err() {
        return None;
    }
    if !model_directory
        .join("model.safetensors.index.json")
        .is_file()
        || !model_directory.join("tokenizer.json").is_file()
    {
        return None;
    }
    let (provider_model_id, revision) =
        provenance_or_config_revision(model_directory, &config_bytes);
    let context_window = config_value
        .get("text_config")
        .and_then(|text_config| text_config.get("model_max_length"))
        .and_then(serde_json::Value::as_u64)
        .and_then(|model_max_length| u32::try_from(model_max_length).ok())
        .filter(|model_max_length| *model_max_length > 1)?;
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
            // Each capability is advertised when the engine serves it
            // (issue #2772): text first, then images and tool calls.
            supports_vision: false,
            supports_reasoning: false,
            supports_tool_calls: false,
        }),
        license: None,
        model_size_bytes: model_weight_bytes(model_directory),
    })
}

/// The bytes of the pack's weight files, which is what a person waits for
/// and what the model holds in memory.
fn model_weight_bytes(model_directory: &Path) -> u64 {
    let Ok(directory_entries) = fs::read_dir(model_directory) else {
        return 0;
    };
    let mut weight_bytes = 0_u64;
    for directory_entry in directory_entries.flatten() {
        let is_weight_file = directory_entry
            .path()
            .extension()
            .is_some_and(|extension| extension == "safetensors");
        if !is_weight_file {
            continue;
        }
        if let Ok(file_metadata) = fs::metadata(directory_entry.path()) {
            weight_bytes = weight_bytes.saturating_add(file_metadata.len());
        }
    }
    weight_bytes
}
