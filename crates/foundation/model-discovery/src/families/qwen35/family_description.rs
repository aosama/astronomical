//! How discovery recognizes the Qwen 3.5 chat family and reads one of its
//! folders, as one description the family list names (issue #2473, Step 5).

use std::fs;
use std::path::Path;

use crate::{
    ChatModelCapabilities, DiscoveredModel, ModelCapabilities, ModelFamilyDescription, ModelKind,
    provenance_or_config_revision,
};

use crate::families::qwen35::{
    QWEN3_5_MODEL_FAMILY, QWEN4_HYBRID_TRANSITIONAL_MODEL_FAMILY, qwen3_5,
};

/// How discovery recognizes and reads a native dense Qwen 3.5 folder.
pub const QWEN3_5_FAMILY_DESCRIPTION: ModelFamilyDescription =
    ModelFamilyDescription::recognized_by_model_type(
        QWEN3_5_MODEL_FAMILY,
        ModelKind::Chat,
        qwen3_5::recognizes_dense_model_type,
        discover_qwen3_5_model,
    );

/// Transitional discovery description for Qwen4 checkpoints (`qwen4_exp` and
/// `qwen4_moe`) routed to the legacy `qwen35` crate until Phase 11 extracts
/// `qwen4-hybrid`.
pub const QWEN4_HYBRID_TRANSITIONAL_FAMILY_DESCRIPTION: ModelFamilyDescription =
    ModelFamilyDescription::recognized_by_model_type(
        QWEN4_HYBRID_TRANSITIONAL_MODEL_FAMILY,
        ModelKind::Chat,
        qwen3_5::recognizes_qwen4_model_type,
        discover_qwen4_hybrid_transitional_model,
    );

/// Projects a native dense Qwen3.5 chat directory into the neutral discovery contract.
pub fn discover_qwen3_5_model(model_directory: &Path, model_id: &str) -> Option<DiscoveredModel> {
    discover_qwen3_5_family_model(model_directory, model_id, QWEN3_5_MODEL_FAMILY)
}

/// Projects a Qwen4 chat directory into the neutral discovery contract.
pub fn discover_qwen4_hybrid_transitional_model(
    model_directory: &Path,
    model_id: &str,
) -> Option<DiscoveredModel> {
    discover_qwen3_5_family_model(
        model_directory,
        model_id,
        QWEN4_HYBRID_TRANSITIONAL_MODEL_FAMILY,
    )
}

pub(crate) fn discover_qwen3_5_family_model(
    model_directory: &Path,
    model_id: &str,
    model_family: crate::ModelFamily,
) -> Option<DiscoveredModel> {
    let config_bytes = fs::read(model_directory.join("config.json")).ok()?;
    let config_value: serde_json::Value = serde_json::from_slice(&config_bytes).ok()?;
    let family_metadata = qwen3_5::discover_model_metadata(model_directory, &config_value)?;
    let (provider_model_id, base_revision) =
        provenance_or_config_revision(model_directory, &config_bytes);
    let revision_with_vision = match family_metadata.ane_vision_manifest_sha256.as_deref() {
        Some(manifest_sha256) => {
            crate::families::qwen35::QwenAneVisionManifest::revision_with_manifest_digest(
                &base_revision,
                manifest_sha256,
            )
        }
        None => base_revision,
    };
    let revision = match family_metadata.ane_prefill_manifest_sha256.as_deref() {
        Some(manifest_sha256) => {
            crate::families::qwen35::QwenAnePrefillManifest::revision_with_manifest_digest_and_capabilities(
                &revision_with_vision,
                manifest_sha256,
                family_metadata.ane_prefill_supports_concurrent_overlap,
            )
        }
        None => revision_with_vision,
    };
    Some(DiscoveredModel {
        model_id: model_id.to_owned(),
        provider_model_id,
        model_family,
        revision,
        model_directory: model_directory.to_path_buf(),
        capabilities: ModelCapabilities::Chat(ChatModelCapabilities {
            context_window: family_metadata.context_window,
            max_input_tokens: family_metadata.max_input_tokens,
            max_output_tokens: family_metadata.max_output_tokens,
            supports_vision: qwen3_5::serves_vision(family_metadata.has_vision, &config_value),
            supports_reasoning: family_metadata.supports_reasoning,
            supports_tool_calls: family_metadata.supports_tool_calls,
            reasoning_efforts: family_metadata.reasoning_efforts,
            default_reasoning_effort: family_metadata.default_reasoning_effort,
        }),
        license: None,
        model_size_bytes: family_metadata.model_size_bytes,
    })
}
