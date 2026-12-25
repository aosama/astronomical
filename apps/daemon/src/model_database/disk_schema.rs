//! Pure-Rust disk-only `DatabaseSchema` inspector for `astronomicald` (`#3519`).
//!
//! Reads a discovered model folder's `config.json` and file sizes directly from
//! disk without linking MLX or model-family execution crates, so `astronomicald`
//! serves `GET /v1/model-database/schema` across Qwen 4 MoE, Qwen 3.5, Bonsai
//! ANE, Inkling 2, and any discovered chat checkpoint on macOS and Linux.

use std::fs;
use std::path::Path;

use config::{DiscoveredModel, ModelCapabilities};
use model_sql_contract::schema::{DatabaseSchema, MemoryFootprintSummary};
use serde_json::Value;

use super::disk_schema_tables::build_tables_for_parsed_checkpoint;

#[derive(Clone, Debug)]
pub(super) struct ParsedCheckpointConfig {
    pub(super) architecture_family: String,
    pub(super) vocabulary_size: u32,
    pub(super) hidden_size: u32,
    pub(super) layer_count: u32,
    pub(super) maximum_context_tokens: u32,
    pub(super) active_experts_per_token: u32,
    pub(super) routed_experts_per_layer: u32,
    pub(super) residual_lane_count: u32,
    pub(super) full_attention_layers: u32,
    pub(super) linear_attention_layers: u32,
    pub(super) quantization_summary: String,
    pub(super) has_ngram_table: bool,
    pub(super) supports_vision: bool,
    pub(super) has_bundled_drafter: bool,
}

/// Builds a four-tier [`DatabaseSchema`] for `discovered_model` from its
/// directory metadata and `config.json` (falling back gracefully when test
/// fixtures use synthetic directories without an on-disk `config.json`).
#[must_use]
pub(crate) fn describe_discovered_model_schema(
    discovered_model: &DiscoveredModel,
) -> DatabaseSchema {
    let parsed = parse_checkpoint_config(discovered_model);
    let footprint = estimate_disk_footprint(
        &discovered_model.model_directory,
        discovered_model.model_size_bytes,
        &parsed,
    );
    let tables = build_tables_for_parsed_checkpoint(&parsed, &footprint);
    DatabaseSchema {
        model_name: discovered_model.model_id.clone(),
        architecture_family: parsed.architecture_family,
        model_directory: discovered_model.model_id.clone(),
        vocabulary_size: parsed.vocabulary_size,
        hidden_size: parsed.hidden_size,
        layer_count: parsed.layer_count,
        maximum_context_tokens: parsed.maximum_context_tokens,
        active_experts_per_token: parsed.active_experts_per_token,
        routed_experts_per_layer: parsed.routed_experts_per_layer,
        residual_lane_count: parsed.residual_lane_count,
        footprint,
        tables,
    }
}

fn parse_checkpoint_config(discovered_model: &DiscoveredModel) -> ParsedCheckpointConfig {
    let (default_ctx, default_vision) = match &discovered_model.capabilities {
        ModelCapabilities::Chat(chat) => (chat.context_window, chat.supports_vision),
        _ => (32_768, false),
    };
    let root_json = fs::read_to_string(discovered_model.model_directory.join("config.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .unwrap_or(Value::Null);
    let text_cfg = root_json.get("text_config").unwrap_or(&root_json);
    let model_type = json_str(text_cfg, "model_type")
        .or_else(|| json_str(&root_json, "model_type"))
        .unwrap_or_else(|| discovered_model.model_family.as_str().to_owned());
    let layer_count = json_u32(text_cfg, "num_hidden_layers").unwrap_or(40);
    let routed_experts = json_u32(text_cfg, "num_experts")
        .or_else(|| json_u32(text_cfg, "n_routed_experts"))
        .unwrap_or(0);
    let active_experts = json_u32(text_cfg, "num_experts_per_tok")
        .map_or(if routed_experts > 0 { 8 } else { 1 }, |v| v.max(1));
    let residual_lanes = json_u32(text_cfg, "hc_num_streams")
        .or_else(|| json_u32(text_cfg, "residual_lane_count"))
        .unwrap_or_else(|| if is_qwen4_type(&model_type) { 4 } else { 1 });
    let has_ngram = text_cfg.get("ngram_vocab_sizes").is_some()
        || text_cfg.get("ngram_emb_dim").is_some()
        || has_ngram_shard_files(&discovered_model.model_directory);
    let (full_attn, linear_attn) =
        resolve_attention_layer_split(text_cfg, &model_type, layer_count);
    ParsedCheckpointConfig {
        architecture_family: format_architecture_family(
            &model_type,
            routed_experts,
            residual_lanes,
        ),
        vocabulary_size: json_u32(text_cfg, "vocab_size").unwrap_or(151_936),
        hidden_size: json_u32(text_cfg, "hidden_size").unwrap_or(2_048),
        layer_count,
        maximum_context_tokens: json_u32(text_cfg, "max_position_embeddings")
            .unwrap_or(default_ctx),
        active_experts_per_token: active_experts,
        routed_experts_per_layer: routed_experts,
        residual_lane_count: residual_lanes,
        full_attention_layers: full_attn,
        linear_attention_layers: linear_attn,
        quantization_summary: extract_quantization_summary(&root_json, text_cfg),
        has_ngram_table: has_ngram,
        supports_vision: default_vision || root_json.get("vision_config").is_some(),
        has_bundled_drafter: has_drafter_subfolder(&discovered_model.model_directory),
    }
}

fn resolve_attention_layer_split(
    text_cfg: &Value,
    model_type: &str,
    layer_count: u32,
) -> (u32, u32) {
    if let Some(layer_types) = text_cfg.get("layer_types").and_then(Value::as_array) {
        let full = layer_types
            .iter()
            .filter(|entry| entry.as_str().is_some_and(|kind| kind.contains("full")))
            .count() as u32;
        return (full, layer_count.saturating_sub(full));
    }
    if let Some(interval) = json_u32(text_cfg, "full_attention_interval").filter(|&v| v > 0) {
        let full = layer_count / interval;
        return (full, layer_count.saturating_sub(full));
    }
    if is_qwen4_type(model_type) || model_type.contains("qwen3_5") {
        let full = (layer_count / 4).max(1);
        (full, layer_count.saturating_sub(full))
    } else {
        (layer_count, 0)
    }
}

fn estimate_disk_footprint(
    model_dir: &Path,
    reported_total_bytes: u64,
    parsed: &ParsedCheckpointConfig,
) -> MemoryFootprintSummary {
    let (scanned_total, ngram_bytes, vision_bytes) = scan_artifact_file_sizes(model_dir);
    let total_bytes = scanned_total.max(reported_total_bytes);
    let effective_ngram = if ngram_bytes > 0 {
        ngram_bytes
    } else if parsed.has_ngram_table {
        total_bytes / 3
    } else {
        0
    };
    let resident_text_bytes = total_bytes
        .saturating_sub(effective_ngram)
        .saturating_sub(vision_bytes);
    let (core_bytes, expert_bytes) = if parsed.routed_experts_per_layer > 0 {
        let core = resident_text_bytes / 5;
        (core, resident_text_bytes.saturating_sub(core))
    } else {
        (resident_text_bytes, 0)
    };
    let recurrent_bytes = u64::from(parsed.linear_attention_layers) * 1_048_576 * 2;
    let kv_per_token = u64::from(parsed.full_attention_layers.max(1)) * 2_048;
    MemoryFootprintSummary {
        total_checkpoint_bytes: total_bytes,
        resident_text_bytes,
        always_resident_core_bytes: core_bytes,
        astro_expert_cache_complete_bytes: expert_bytes,
        ssd_ngram_table_bytes: effective_ngram,
        vision_tower_bytes: vision_bytes,
        fixed_recurrent_state_bytes: recurrent_bytes,
        kv_state_bytes_per_token: kv_per_token,
    }
}

fn scan_artifact_file_sizes(model_dir: &Path) -> (u64, u64, u64) {
    let Ok(entries) = fs::read_dir(model_dir) else {
        return (0, 0, 0);
    };
    let mut total = 0_u64;
    let mut ngram = 0_u64;
    let mut vision = 0_u64;
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if !lower.ends_with(".safetensors") && !lower.ends_with(".atlas") {
            continue;
        }
        let size = entry.metadata().map_or(0, |meta| meta.len());
        total = total.saturating_add(size);
        if lower.contains("ngram") {
            ngram = ngram.saturating_add(size);
        } else if lower.contains("vision") {
            vision = vision.saturating_add(size);
        }
    }
    (total, ngram, vision)
}

fn extract_quantization_summary(root_json: &Value, text_cfg: &Value) -> String {
    let q_obj = root_json
        .get("quantization")
        .or_else(|| root_json.get("quantization_config"))
        .or_else(|| text_cfg.get("quantization"));
    if let Some(obj) = q_obj {
        let bits = json_u32(obj, "bits").unwrap_or(4);
        let group = json_u32(obj, "group_size").unwrap_or(64);
        return format!("{bits}-bit quantized (group={group})");
    }
    "Native checkpoint precision".to_owned()
}

fn format_architecture_family(model_type: &str, routed_experts: u32, lanes: u32) -> String {
    if is_qwen4_type(model_type) {
        format!("Qwen 4 MoE ({lanes}-lane HyperConnections)")
    } else if routed_experts > 0 {
        format!("{model_type} (Sparse MoE, {routed_experts} experts/layer)")
    } else {
        format!("{model_type} (Dense Transformer)")
    }
}

fn is_qwen4_type(model_type: &str) -> bool {
    let lower = model_type.to_ascii_lowercase();
    lower.contains("qwen4") || lower.contains("flash_next")
}

fn has_ngram_shard_files(model_dir: &Path) -> bool {
    fs::read_dir(model_dir).ok().is_some_and(|mut entries| {
        entries.any(|entry| {
            entry.ok().is_some_and(|item| {
                item.file_name()
                    .to_string_lossy()
                    .to_ascii_lowercase()
                    .contains("ngram")
            })
        })
    })
}

fn has_drafter_subfolder(model_dir: &Path) -> bool {
    ["dflash_drafter", "drafter", "speculator"]
        .iter()
        .any(|folder| model_dir.join(folder).is_dir())
}

fn json_u32(value: &Value, key: &str) -> Option<u32> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|num| u32::try_from(num).ok())
}

fn json_str(value: &Value, key: &str) -> Option<String> {
    value.get(key).and_then(Value::as_str).map(str::to_owned)
}
