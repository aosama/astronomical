//! Internal localhost `PUT /v1/config/neural-engine-prefill` endpoint.
//!
//! Both the macOS menu-bar popover and Observatory's Apple Neural Engine panel
//! update `chunking.neural_engine_prefill_mode` (`"off"`, `"thermal_offload"`,
//! or `"concurrent_overlap"`) through this endpoint. It takes the same lock,
//! validation, save, and reload path as Observatory's Settings page so every
//! surface stays in sync.

use crate::application::ApplicationState;
use crate::rest::config_section_write::{document_with_section_values, write_config_document_with};
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct NeuralEnginePrefillSettingRequest {
    neural_engine_prefill_mode: String,
    /// Optional loaded model identity whose per-model `chunking.neural_engine_prefill_mode`
    /// override is cleared so the global toggle is never silently shadowed.
    model_id: Option<String>,
}

/// Applies `neural_engine_prefill_mode` globally under `chunking` and clears any
/// shadowing per-model override for `model_id` (pruning empty parent objects).
pub(super) fn document_with_neural_engine_prefill_mode(
    config_document: serde_json::Value,
    mode: &str,
    model_id: Option<&str>,
) -> serde_json::Value {
    let mut updated = document_with_section_values(
        config_document,
        "chunking",
        &[("neural_engine_prefill_mode", serde_json::json!(mode))],
    );
    if let Some(model_id) = model_id.filter(|id| !id.trim().is_empty()) {
        clear_per_model_prefill_mode_override(&mut updated, model_id);
    }
    updated
}

fn clear_per_model_prefill_mode_override(document: &mut serde_json::Value, model_id: &str) {
    let Some(models) = document
        .as_object_mut()
        .and_then(|root| root.get_mut("models"))
        .and_then(serde_json::Value::as_object_mut)
    else {
        return;
    };
    let should_remove_model_entry = {
        let Some(model_entry) = models
            .get_mut(model_id)
            .and_then(serde_json::Value::as_object_mut)
        else {
            return;
        };
        let should_remove_chunking = model_entry
            .get_mut("chunking")
            .and_then(serde_json::Value::as_object_mut)
            .is_some_and(|chunking| {
                chunking.remove("neural_engine_prefill_mode");
                chunking.is_empty()
            });
        if should_remove_chunking {
            model_entry.remove("chunking");
        }
        model_entry.is_empty()
    };
    if should_remove_model_entry {
        models.remove(model_id);
    }
}

pub(crate) async fn update_neural_engine_prefill_setting(
    State(application_state): State<ApplicationState>,
    Json(request): Json<NeuralEnginePrefillSettingRequest>,
) -> Response {
    if !matches!(
        request.neural_engine_prefill_mode.as_str(),
        "off" | "thermal_offload" | "concurrent_overlap"
    ) {
        return (
            StatusCode::BAD_REQUEST,
            "neural_engine_prefill_mode must be \"off\", \"thermal_offload\", or \"concurrent_overlap\"",
        )
            .into_response();
    }
    let requested_mode = request.neural_engine_prefill_mode;
    let requested_model_id = request.model_id;
    write_config_document_with(application_state, move |current_document| {
        document_with_neural_engine_prefill_mode(
            current_document,
            &requested_mode,
            requested_model_id.as_deref(),
        )
    })
    .await
}
