//! The conditions a model was served under, read from the engine's own status
//! after it has loaded the model: the memory limit it applied, whether the
//! weights streamed from the SSD, and the drafter in use.
//!
//! They come from the engine and not from the command line, because a figure
//! is only comparable across releases when its conditions are what the engine
//! really did: a requested limit the engine adjusted, or a drafter it refused
//! to load, would otherwise be recorded as if it had happened.

use serde_json::Value;

use crate::release_speed::speed_ledger::{DrafterInUse, WeightsPlacement};

#[derive(Clone, Debug, PartialEq)]
pub struct ServedConditions {
    pub maximum_mlx_memory_gb: Option<u64>,
    pub mlx_memory_limit_bytes: u64,
    pub weights_placement: WeightsPlacement,
    pub drafter: DrafterInUse,
    pub multi_token_prediction_draft_tokens: Option<u32>,
}

/// The conditions of the model the engine is serving, which must be the one
/// just measured.
pub fn served_conditions(
    status_document: &Value,
    model_id: &str,
) -> Result<ServedConditions, String> {
    let ready_model_id = status_document["ready_model_id"].as_str();
    if ready_model_id != Some(model_id) {
        return Err(format!(
            "the engine reports {} ready, not {model_id}",
            ready_model_id.unwrap_or("no model")
        ));
    }
    let mlx_memory_limit_bytes = status_document["mlx_memory_ceiling_bytes"]
        .as_u64()
        .ok_or("the engine's status gives no memory limit")?;
    Ok(ServedConditions {
        maximum_mlx_memory_gb: status_document["configured_maximum_mlx_memory_gb"].as_u64(),
        mlx_memory_limit_bytes,
        weights_placement: weights_placement(status_document, mlx_memory_limit_bytes),
        drafter: drafter_in_use(&status_document["draft_model"]),
        multi_token_prediction_draft_tokens: status_document["configuration"]["ready_model"]
            ["chunking"]["multi_token_prediction_draft_tokens"]["effective"]
            .as_u64()
            .and_then(|draft_tokens| u32::try_from(draft_tokens).ok()),
    })
}

/// The most MLX memory the last finished reply had in use, from the engine's
/// status; `None` from an engine that reports none.
#[must_use]
pub fn last_reply_peak_mlx_memory_bytes(status_document: &Value) -> Option<u64> {
    status_document["last_reply_peak_mlx_memory_bytes"].as_u64()
}

/// Whether the last completed reply streamed weights from storage according to
/// the engine's request-scoped `expert_memory_mode`.
#[must_use]
pub fn last_reply_streamed_weights(status_document: &Value) -> bool {
    matches!(
        status_document["expert_memory_mode"].as_str(),
        Some("hybrid" | "paged")
    )
}

/// The engine reports how the loaded model's weights are held: `resident`
/// when all of them are in memory (a dense model reports it too), `hybrid` or
/// `paged` when the last reply streamed from the SSD.
///
/// Right after the cold-load warm-up reply, a sparse model that seated 100% of
/// its layers into `astro_expert_cache` still reports `expert_memory_mode =
/// "hybrid"` because the warm-up reply itself read those layers from storage to
/// populate RAM. Checking `expert_residency` detects that every weight is now
/// seated in memory; `measure_one_reply` then downgrades back to `Streamed` if
/// any measured reply actually streams from storage.
fn weights_placement(status_document: &Value, mlx_memory_limit_bytes: u64) -> WeightsPlacement {
    if all_weights_currently_resident(&status_document["expert_residency"]) {
        return WeightsPlacement::InMemory;
    }
    match status_document["expert_memory_mode"].as_str() {
        Some("resident") => WeightsPlacement::InMemory,
        Some(_) => WeightsPlacement::Streamed,
        None if status_document["ready_model_size_bytes"]
            .as_u64()
            .is_some_and(|model_size_bytes| model_size_bytes > mlx_memory_limit_bytes) =>
        {
            WeightsPlacement::Streamed
        }
        None => WeightsPlacement::InMemory,
    }
}

/// True when the engine's live residency telemetry shows every sparse expert
/// layer or every dense decoder layer seated in memory.
fn all_weights_currently_resident(expert_residency: &Value) -> bool {
    if let Some(dense_layers) = expert_residency["dense_layers"].as_object() {
        let decoder_layer_count = dense_layers
            .get("decoder_layer_count")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let streamed_layer_payload_bytes = dense_layers
            .get("streamed_layer_payload_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(u64::MAX);
        return decoder_layer_count > 0 && streamed_layer_payload_bytes == 0;
    }
    let complete_expert_payload_bytes = expert_residency["complete_expert_payload_byte_count"]
        .as_u64()
        .unwrap_or(0);
    let resident_expert_payload_bytes = expert_residency["resident_expert_payload_bytes"]
        .as_u64()
        .unwrap_or(0);
    complete_expert_payload_bytes > 0
        && resident_expert_payload_bytes >= complete_expert_payload_bytes
}

/// Only a drafter the engine loaded and drafts with counts; one that is
/// installed but unavailable under this load is none.
fn drafter_in_use(draft_model_status: &Value) -> DrafterInUse {
    if draft_model_status["state"] != "drafting" {
        return DrafterInUse::None;
    }
    match draft_model_status["generation"].as_str() {
        Some("dflash") => DrafterInUse::Dflash,
        Some("dflash2") => DrafterInUse::Dflash2,
        _ => DrafterInUse::None,
    }
}

#[cfg(test)]
#[path = "served_conditions_tests.rs"]
mod served_conditions_tests;
