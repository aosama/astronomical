//! Family-owned shallow discovery rules for executable Qwen3.5 and Qwen4 artifacts.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use crate::families::qwen35::ane_prefill_manifest::QwenAnePrefillManifest;
use crate::families::qwen35::ane_vision_manifest::QwenAneVisionManifest;
use crate::{ModelFamily, ReasoningEffort};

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

/// Lowest context window disk discovery and download preflight accept: one token for the prompt
/// and one for the completion. Anything smaller cannot serve a single user turn.
pub const MINIMUM_SERVABLE_CONTEXT_WINDOW_TOKENS: u64 = 2;

/// Family-derived metadata returned to neutral discovery orchestration.
pub(super) struct Qwen3_5DiscoveredModelMetadata {
    pub context_window: u32,
    pub max_input_tokens: u32,
    pub max_output_tokens: u32,
    pub has_vision: bool,
    pub supports_reasoning: bool,
    pub supports_tool_calls: bool,
    pub reasoning_efforts: Vec<ReasoningEffort>,
    pub default_reasoning_effort: Option<ReasoningEffort>,
    pub model_size_bytes: u64,
    pub ane_vision_manifest_sha256: Option<String>,
    pub ane_prefill_manifest_sha256: Option<String>,
    pub ane_prefill_supports_concurrent_overlap: bool,
}

/// Recognizes only native dense Qwen 3.5 checkpoints (`qwen3_5`).
/// MoE and Qwen4 checkpoints are claimed by `QWEN3_5_MOE_FAMILY_DESCRIPTION`
/// transitionally until Phases 10 and 11 extract them into isolated crates.
pub fn recognizes_dense_model_type(model_type: Option<&str>) -> bool {
    matches!(model_type, Some("qwen3_5"))
}

/// Recognizes only Qwen4 hybrid checkpoints (`qwen4_exp` and `qwen4_moe`)
/// routed transitionally to the legacy `qwen35` crate until Phase 11 extracts
/// `qwen4-hybrid`.
pub fn recognizes_qwen4_model_type(model_type: Option<&str>) -> bool {
    matches!(
        model_type,
        Some(QWEN4_EXP_MODEL_TYPE) | Some(QWEN4_MOE_MODEL_TYPE)
    )
}

/// Recognizes any Qwen 3.5 or Qwen4 model type (dense, MoE, or Qwen4).
#[cfg(test)]
pub fn recognizes_model_type(model_type: Option<&str>) -> bool {
    recognizes_dense_model_type(model_type)
        || crate::families::qwen35_moe::recognizes_qwen3_5_moe_model_type(model_type)
        || recognizes_qwen4_model_type(model_type)
}

/// The `model_type` of Qwen3.8-Flash-Next.
pub const QWEN4_EXP_MODEL_TYPE: &str = "qwen4_exp";
/// The `model_type` of Qwen4 MoE checkpoints (such as Qwen4-35B-A3B).
pub const QWEN4_MOE_MODEL_TYPE: &str = "qwen4_moe";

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
fn native_reasoning_efforts(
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

/// Whether the folder's image input is served. Both Qwen3.5 and Qwen4 checkpoints
/// share the same vision tower architecture and serve image requests (#2918).
#[must_use]
pub fn serves_vision(has_vision_tower: bool, _config_value: &serde_json::Value) -> bool {
    has_vision_tower
}

/// Validates shallow Qwen completeness and derives public discovery metadata.
pub(super) fn discover_model_metadata(
    model_directory: &Path,
    config_value: &serde_json::Value,
) -> Option<Qwen3_5DiscoveredModelMetadata> {
    // An Expert Atlas model declares itself with its manifest and carries no
    // shard index; it discovers through its manifest and resident bundle.
    // The manifest's format is checked, not just its file name: a stock
    // checkpoint may ship an unrelated `manifest.json`.
    if expert_atlas::declares_atlas_manifest(model_directory) {
        return discover_atlas_model_metadata(model_directory, config_value);
    }
    if !model_directory
        .join("model.safetensors.index.json")
        .is_file()
        || !has_qwen_tokenizer_files(model_directory)
    {
        return None;
    }

    let has_safetensors_vision = inspect_shard_index_vision(model_directory)?;
    let (has_vision, ane_vision_payload_bytes, ane_vision_manifest_sha256) =
        resolve_qwen_vision_metadata(model_directory, has_safetensors_vision)?;
    let (
        ane_prefill_payload_bytes,
        ane_prefill_manifest_sha256,
        ane_prefill_supports_concurrent_overlap,
    ) = resolve_qwen_prefill_metadata(model_directory)?;

    let context_window_tokens = context_window_tokens(config_value);
    let context_window = u32::try_from(context_window_tokens).map_err(|_| ()).ok()?;
    if context_window_tokens < MINIMUM_SERVABLE_CONTEXT_WINDOW_TOKENS {
        return None;
    }
    let protocol_maximum_output_tokens = u32::from(u16::MAX).min(context_window - 1);

    let (reasoning_efforts, default_reasoning_effort) = native_reasoning_efforts(config_value);
    let safetensors_payload_bytes = measure_model_weight_payload_bytes(model_directory)?;
    Some(Qwen3_5DiscoveredModelMetadata {
        context_window,
        max_input_tokens: context_window - 1,
        max_output_tokens: protocol_maximum_output_tokens,
        has_vision,
        // The Qwen text processor owns both structured output contracts.
        supports_reasoning: true,
        supports_tool_calls: true,
        reasoning_efforts,
        default_reasoning_effort,
        model_size_bytes: safetensors_payload_bytes
            .checked_add(ane_vision_payload_bytes)?
            .checked_add(ane_prefill_payload_bytes)?,
        ane_vision_manifest_sha256,
        ane_prefill_manifest_sha256,
        ane_prefill_supports_concurrent_overlap,
    })
}

/// Verifies every mandatory safetensors shard listed in the shard index exists
/// on disk and reports whether the index contains safetensors vision tensors.
fn inspect_shard_index_vision(model_directory: &Path) -> Option<bool> {
    let index_path = model_directory.join("model.safetensors.index.json");
    let Ok(index_bytes) = fs::read(&index_path) else {
        return Some(false);
    };
    let Ok(index_document) = serde_json::from_slice::<serde_json::Value>(&index_bytes) else {
        return Some(false);
    };
    let Some(weight_map) = index_document
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
    else {
        return Some(false);
    };
    let shard_file_names = all_shard_file_names(weight_map);
    let required_shard_file_names = required_shard_file_names(weight_map);
    for shard_file_name in &shard_file_names {
        if !model_directory.join(shard_file_name).is_file()
            && required_shard_file_names.contains(shard_file_name)
        {
            return None;
        }
    }
    Some(weight_map.keys().any(|tensor_name| {
        tensor_name.starts_with("vision_tower.")
            || tensor_name.starts_with("model.vision_tower.")
            || tensor_name.starts_with("model.visual.")
    }))
}

/// Resolves whether a Qwen3.5/Qwen4 folder carries safetensors vision weights
/// or a pre-baked Apple Neural Engine vision sidecar, failing closed if both
/// are present simultaneously.
fn resolve_qwen_vision_metadata(
    model_directory: &Path,
    has_safetensors_vision: bool,
) -> Option<(bool, u64, Option<String>)> {
    let ane_vision_sidecar =
        QwenAneVisionManifest::read_optional_from_directory(model_directory).ok()?;
    if has_safetensors_vision && ane_vision_sidecar.is_some() {
        return None;
    }
    let has_vision = has_safetensors_vision || ane_vision_sidecar.is_some();
    let ane_vision_payload_bytes = ane_vision_sidecar
        .as_ref()
        .map_or(0, |sidecar| sidecar.sidecar_payload_bytes);
    let ane_vision_manifest_sha256 = ane_vision_sidecar.map(|sidecar| sidecar.manifest_sha256);
    Some((
        has_vision,
        ane_vision_payload_bytes,
        ane_vision_manifest_sha256,
    ))
}

/// Resolves an optional pre-baked Apple Neural Engine text-prefill sidecar
/// (`astronomical-ane-prefill.json`). Unlike vision, GPU safetensors remain
/// intact alongside it; invalid manifests fail closed.
fn resolve_qwen_prefill_metadata(model_directory: &Path) -> Option<(u64, Option<String>, bool)> {
    let ane_prefill_sidecar =
        QwenAnePrefillManifest::read_optional_from_directory(model_directory).ok()?;
    let payload_bytes = ane_prefill_sidecar
        .as_ref()
        .map_or(0, |sidecar| sidecar.sidecar_payload_bytes);
    let supports_concurrent_overlap = ane_prefill_sidecar
        .as_ref()
        .is_some_and(|sidecar| sidecar.manifest.supports_concurrent_overlap());
    let manifest_sha256 = ane_prefill_sidecar.map(|sidecar| sidecar.manifest_sha256);
    Some((payload_bytes, manifest_sha256, supports_concurrent_overlap))
}

/// Reads the effective context window exactly like disk discovery: the text config carries it
/// first, and a plain text-only config declares it at the root. Zero means the document declares
/// no usable context window.
#[must_use]
pub fn context_window_tokens(config_value: &serde_json::Value) -> u64 {
    config_value
        .get("text_config")
        .and_then(|text_config| text_config.get("max_position_embeddings"))
        .or_else(|| config_value.get("max_position_embeddings"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or_default()
}

/// Extracts the shard file names disk discovery and download preflight both treat as mandatory:
/// every shard that carries at least one tensor. Entries that do not map a tensor to a string
/// shard are skipped, mirroring disk discovery's tolerance.
#[must_use]
pub fn required_shard_file_names(
    weight_map: &serde_json::Map<String, serde_json::Value>,
) -> HashSet<String> {
    weight_map
        .iter()
        .filter_map(|(tensor_name, tensor_shard_file_name)| {
            tensor_shard_file_name
                .as_str()
                .map(|shard| (tensor_name, shard))
        })
        .map(|(_, shard)| shard.to_owned())
        .collect()
}

fn all_shard_file_names(
    weight_map: &serde_json::Map<String, serde_json::Value>,
) -> HashSet<String> {
    weight_map
        .values()
        .filter_map(serde_json::Value::as_str)
        .map(str::to_owned)
        .collect()
}

/// Discovers an Expert Atlas model from its manifest and resident weight
/// bundle. The manifest replaces the shard index; a separate vision bundle
/// travels beside the resident weights unchanged. Any other manifest
/// (including the retired version 3 per-expert packs, which nothing serves)
/// is not a model.
fn discover_atlas_model_metadata(
    model_directory: &Path,
    config_value: &serde_json::Value,
) -> Option<Qwen3_5DiscoveredModelMetadata> {
    if !expert_atlas::declares_atlas_manifest(model_directory)
        || !has_qwen_tokenizer_files(model_directory)
    {
        return None;
    }
    if !model_directory
        .join(expert_atlas::RESIDENT_BUNDLE_FILE_NAME)
        .is_file()
    {
        return None;
    }
    let has_vision = model_directory
        .join("optiq/optiq_vision.safetensors")
        .is_file();

    let context_window_tokens = context_window_tokens(config_value);
    let context_window = u32::try_from(context_window_tokens).map_err(|_| ()).ok()?;
    if context_window_tokens < MINIMUM_SERVABLE_CONTEXT_WINDOW_TOKENS {
        return None;
    }
    let protocol_maximum_output_tokens = u32::from(u16::MAX).min(context_window - 1);

    let (reasoning_efforts, default_reasoning_effort) = native_reasoning_efforts(config_value);
    Some(Qwen3_5DiscoveredModelMetadata {
        context_window,
        max_input_tokens: context_window - 1,
        max_output_tokens: protocol_maximum_output_tokens,
        has_vision,
        supports_reasoning: true,
        supports_tool_calls: true,
        reasoning_efforts,
        default_reasoning_effort,
        model_size_bytes: measure_model_weight_payload_bytes(model_directory)?,
        ane_vision_manifest_sha256: None,
        ane_prefill_manifest_sha256: None,
        ane_prefill_supports_concurrent_overlap: false,
    })
}

/// Whether `model_directory` ships a supported Qwen tokenizer: either HuggingFace
/// `tokenizer.json` or Qwen4's native `tiktoken.model` + `tokenizer_config.json` pair.
#[must_use]
pub fn has_qwen_tokenizer_files(model_directory: &Path) -> bool {
    model_directory.join("tokenizer.json").is_file()
        || (model_directory.join("tiktoken.model").is_file()
            && model_directory.join("tokenizer_config.json").is_file())
}

fn measure_model_weight_payload_bytes(model_directory: &Path) -> Option<u64> {
    let mut pending_directories = vec![model_directory.to_path_buf()];
    let mut measured_safetensors_paths = HashSet::new();
    let mut model_size_bytes = 0_u64;
    while let Some(pending_directory) = pending_directories.pop() {
        for directory_entry in fs::read_dir(pending_directory).ok()? {
            let directory_entry = directory_entry.ok()?;
            let entry_path = directory_entry.path();
            let entry_file_type = directory_entry.file_type().ok()?;
            if entry_file_type.is_dir() {
                pending_directories.push(entry_path);
                continue;
            }
            // Atlas expert records are weight payload too: leaving them out
            // would report an Atlas model as a fraction of its real size.
            let is_weight_payload_file = matches!(
                entry_path
                    .extension()
                    .and_then(|extension| extension.to_str()),
                Some("safetensors" | "atlas")
            );
            if !is_weight_payload_file || !entry_path.is_file() {
                continue;
            }
            let canonical_safetensors_path = fs::canonicalize(&entry_path).ok()?;
            if measured_safetensors_paths.insert(canonical_safetensors_path) {
                model_size_bytes =
                    model_size_bytes.checked_add(fs::metadata(entry_path).ok()?.len())?;
            }
        }
    }
    Some(model_size_bytes)
}

/// The native dense Qwen 3.5 chat family (`qwen3_5`).
pub const QWEN3_5_MODEL_FAMILY: ModelFamily = ModelFamily::named("qwen3_5");

/// Transitional family identifier for Qwen4 checkpoints served by the legacy
/// `qwen35` crate until Phase 11 extracts `qwen4-hybrid`.
pub const QWEN4_HYBRID_TRANSITIONAL_MODEL_FAMILY: ModelFamily =
    ModelFamily::named("qwen4_hybrid_transitional");

#[cfg(test)]
#[path = "qwen3_5_tests.rs"]
mod qwen3_5_tests;
