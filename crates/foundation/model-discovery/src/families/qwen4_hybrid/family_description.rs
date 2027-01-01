//! Family description and metadata constants for Qwen4 Hybrid checkpoints
//! (`qwen4_exp` and `qwen4_moe`).

use std::path::Path;

use crate::families::qwen35::discover_qwen3_5_family_model;
use crate::{DiscoveredModel, ModelFamily, ModelFamilyDescription, ModelKind, ReasoningEffort};

/// The isolated 4-lane Qwen4 Hybrid chat family identifier (`qwen4_hybrid`).
pub const QWEN4_HYBRID_MODEL_FAMILY: ModelFamily = ModelFamily::named("qwen4_hybrid");

/// The `model_type` of Qwen3.8-Flash-Next (`qwen4_exp`).
pub const QWEN4_EXP_MODEL_TYPE: &str = "qwen4_exp";

/// The `model_type` of Qwen4 MoE checkpoints (`qwen4_moe`).
pub const QWEN4_MOE_MODEL_TYPE: &str = "qwen4_moe";

/// Formal reasoning-effort levels post-trained into Qwen4 MoE (`qwen4_moe`)
/// checkpoints (`encoding_qwen4.py`), ordered ascending for UI/TUI cycling.
pub const QWEN4_MOE_REASONING_EFFORTS: [ReasoningEffort; 4] = [
    ReasoningEffort::Off,
    ReasoningEffort::Low,
    ReasoningEffort::High,
    ReasoningEffort::Xhigh,
];

/// Native default reasoning effort for Qwen4 MoE checkpoints when a request
/// omits `reasoning_effort`.
pub const QWEN4_MOE_DEFAULT_REASONING_EFFORT: ReasoningEffort = ReasoningEffort::High;

/// Discovery description for Qwen4 Hybrid checkpoints (`qwen4_exp` and
/// `qwen4_moe`), including optional Apple Neural Engine vision and prefill
/// sidecars.
pub const QWEN4_HYBRID_FAMILY_DESCRIPTION: ModelFamilyDescription =
    ModelFamilyDescription::recognized_by_model_type(
        QWEN4_HYBRID_MODEL_FAMILY,
        ModelKind::Chat,
        recognizes_qwen4_model_type,
        discover_qwen4_hybrid_model,
    );

/// Recognizes only Qwen4 Hybrid checkpoints (`qwen4_exp` and `qwen4_moe`).
#[must_use]
pub fn recognizes_qwen4_model_type(model_type: Option<&str>) -> bool {
    matches!(
        model_type,
        Some(QWEN4_EXP_MODEL_TYPE) | Some(QWEN4_MOE_MODEL_TYPE)
    )
}

/// Returns whether `config.json` declares a Qwen4 MoE checkpoint (`qwen4_moe`)
/// either at the top level or under `text_config`.
#[must_use]
pub fn is_qwen4_moe_config(config_value: &serde_json::Value) -> bool {
    let root_model_type = config_value
        .get("model_type")
        .and_then(serde_json::Value::as_str);
    let text_model_type = config_value
        .get("text_config")
        .and_then(|text_config| text_config.get("model_type"))
        .and_then(serde_json::Value::as_str);
    root_model_type == Some(QWEN4_MOE_MODEL_TYPE) || text_model_type == Some(QWEN4_MOE_MODEL_TYPE)
}

/// Returns the native reasoning-effort levels and default for `config_value`.
///
/// Only `qwen4_moe` checkpoints use `encoding_qwen4.py` with formal trained
/// effort levels (`off`, `low`, `high`, `xhigh`, default `high`). `qwen4_exp`
/// and `qwen3_5` checkpoints run under binary thinking and advertise none.
#[must_use]
pub fn native_reasoning_efforts(
    config_value: &serde_json::Value,
) -> (Vec<ReasoningEffort>, Option<ReasoningEffort>) {
    if is_qwen4_moe_config(config_value) {
        (
            QWEN4_MOE_REASONING_EFFORTS.to_vec(),
            Some(QWEN4_MOE_DEFAULT_REASONING_EFFORT),
        )
    } else {
        (Vec::new(), None)
    }
}

/// Projects a Qwen4 Hybrid directory into the neutral discovery contract.
pub fn discover_qwen4_hybrid_model(
    model_directory: &Path,
    model_id: &str,
) -> Option<DiscoveredModel> {
    discover_qwen3_5_family_model(model_directory, model_id, QWEN4_HYBRID_MODEL_FAMILY)
}

#[cfg(test)]
#[path = "qwen4_hybrid_tests.rs"]
mod qwen4_hybrid_tests;
