//! Family description for native 1-lane sparse MoE Qwen 3.5 checkpoints.

use std::path::Path;

use crate::families::qwen35::discover_qwen3_5_family_model;
use crate::{DiscoveredModel, ModelFamily, ModelFamilyDescription, ModelKind};

/// The native 1-lane sparse MoE Qwen 3.5 chat family (`qwen3_5_moe`).
pub const QWEN3_5_MOE_MODEL_FAMILY: ModelFamily = ModelFamily::named("qwen3_5_moe");

/// Discovery description for native 1-lane sparse MoE Qwen 3.5 checkpoints
/// (`qwen3_5_moe` and `qwen3_5_moe_vision`, including Expert Atlas bundles).
pub const QWEN3_5_MOE_FAMILY_DESCRIPTION: ModelFamilyDescription =
    ModelFamilyDescription::recognized_by_model_type(
        QWEN3_5_MOE_MODEL_FAMILY,
        ModelKind::Chat,
        recognizes_qwen3_5_moe_model_type,
        discover_qwen3_5_moe_model,
    );

/// Recognizes only native 1-lane sparse MoE Qwen 3.5 checkpoints.
#[must_use]
pub fn recognizes_qwen3_5_moe_model_type(model_type: Option<&str>) -> bool {
    matches!(model_type, Some("qwen3_5_moe") | Some("qwen3_5_moe_vision"))
}

/// Projects a native 1-lane sparse MoE Qwen 3.5 directory (safetensors or
/// Expert Atlas) into the neutral discovery contract.
pub fn discover_qwen3_5_moe_model(
    model_directory: &Path,
    model_id: &str,
) -> Option<DiscoveredModel> {
    discover_qwen3_5_family_model(model_directory, model_id, QWEN3_5_MOE_MODEL_FAMILY)
}
