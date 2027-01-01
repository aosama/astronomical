//! Discovery description for folded ternary packs (`prism_hadamard_qwen35`).

use std::fs;
use std::path::Path;

use crate::families::prism_ternary::prism_hadamard_qwen35;
use crate::{
    ChatModelCapabilities, DiscoveredModel, ModelCapabilities, ModelFamilyDescription, ModelKind,
    ModelLicense, provenance_or_config_revision,
};

/// How discovery recognizes and reads a folder of this family.
pub const PRISM_HADAMARD_QWEN35_FAMILY_DESCRIPTION: ModelFamilyDescription =
    ModelFamilyDescription::recognized_by_model_type(
        prism_hadamard_qwen35::PRISM_HADAMARD_QWEN35_MODEL_FAMILY,
        ModelKind::Chat,
        prism_hadamard_qwen35::recognizes_model_type,
        discover_prism_hadamard_qwen35_model,
    );

/// Projects a folded ternary pack directory into the neutral discovery contract.
pub fn discover_prism_hadamard_qwen35_model(
    model_directory: &Path,
    model_id: &str,
) -> Option<DiscoveredModel> {
    let config_bytes = fs::read(model_directory.join("config.json")).ok()?;
    let config_value: serde_json::Value = serde_json::from_slice(&config_bytes).ok()?;
    let family_metadata =
        prism_hadamard_qwen35::discover_model_metadata(model_directory, &config_value)?;
    let (provider_model_id, revision) =
        provenance_or_config_revision(model_directory, &config_bytes);
    Some(DiscoveredModel {
        model_id: model_id.to_owned(),
        provider_model_id,
        model_family: prism_hadamard_qwen35::PRISM_HADAMARD_QWEN35_MODEL_FAMILY,
        revision,
        model_directory: model_directory.to_path_buf(),
        capabilities: ModelCapabilities::Chat(ChatModelCapabilities {
            context_window: family_metadata.context_window,
            max_input_tokens: family_metadata.max_input_tokens,
            max_output_tokens: family_metadata.max_output_tokens,
            supports_vision: prism_hadamard_qwen35::serves_vision(&config_value),
            supports_reasoning: family_metadata.supports_reasoning,
            supports_tool_calls: family_metadata.supports_tool_calls,
            reasoning_efforts: Vec::new(),
            default_reasoning_effort: None,
        }),
        license: Some(ModelLicense::Apache20),
        model_size_bytes: family_metadata.model_size_bytes,
    })
}
