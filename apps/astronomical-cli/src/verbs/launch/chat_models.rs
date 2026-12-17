//! Selects installed chat models from `/v1/models` for one harness. A model is
//! a launch target only when it advertises the endpoint that harness speaks,
//! so image and embedding models, and any chat model serving another
//! protocol only, never reach a harness that could not talk to them.

use std::collections::HashSet;

use serde_json::Value;

use crate::verbs::launch::LaunchError;

/// One chat model the launched session may use.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InstalledChatModel {
    pub model_id: String,
    pub context_window_tokens: Option<u32>,
    /// The longest prompt the daemon accepts, which is smaller than the
    /// window because the reply needs room; harnesses that budget the prompt
    /// and the reply separately (Copilot CLI) read this rather than the window.
    pub max_input_tokens: Option<u32>,
    pub max_output_tokens: Option<u32>,
    /// Whether the model reads pictures (`input_modalities` holds `image`),
    /// so a harness that assumes text-only for unknown models can be told.
    pub accepts_images: bool,
    /// Whether the model answers with thinking (`supports_reasoning`), so a
    /// harness that offers thinking levels can offer them for it.
    pub supports_reasoning: bool,
    /// Native reasoning-effort levels advertised by the model (for example,
    /// `["off", "low", "high", "xhigh"]` on Qwen4 MoE); empty when the model
    /// has no formal trained effort levels or does not support reasoning.
    pub reasoning_efforts: Vec<String>,
}

#[cfg(test)]
impl InstalledChatModel {
    /// A text-only model with no advertised prompt or reply limits, the
    /// shape every harness's configuration tests start from.
    pub(crate) fn text_model(model_id: &str, context_window_tokens: Option<u32>) -> Self {
        Self {
            model_id: model_id.to_owned(),
            context_window_tokens,
            max_input_tokens: None,
            max_output_tokens: None,
            accepts_images: false,
            supports_reasoning: false,
            reasoning_efforts: Vec::new(),
        }
    }
}

/// Keeps advertised order so the picker matches the installed-model listing.
pub fn chat_models_from_models_document(
    models_document: &Value,
    harness_endpoint: &str,
) -> Result<Vec<InstalledChatModel>, LaunchError> {
    let Some(advertised_models) = models_document.get("data").and_then(Value::as_array) else {
        return Err(LaunchError::ModelListUnavailable);
    };
    let mut chat_models = Vec::new();
    for advertised_model in advertised_models {
        let Some(model_id) = advertised_model.get("id").and_then(Value::as_str) else {
            continue;
        };
        if !advertises_endpoint(advertised_model, harness_endpoint) {
            continue;
        }
        let supports_reasoning = advertised_model
            .get("supports_reasoning")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        chat_models.push(InstalledChatModel {
            model_id: model_id.to_owned(),
            context_window_tokens: advertised_token_count(advertised_model, "context_window"),
            max_input_tokens: advertised_token_count(advertised_model, "max_input_tokens"),
            max_output_tokens: advertised_token_count(advertised_model, "max_output_tokens"),
            accepts_images: advertises_string(advertised_model, "input_modalities", "image"),
            supports_reasoning,
            reasoning_efforts: advertised_reasoning_efforts(advertised_model, supports_reasoning),
        });
    }
    Ok(chat_models)
}

fn advertised_token_count(advertised_model: &Value, field_name: &str) -> Option<u32> {
    let token_count = advertised_model.get(field_name)?.as_u64()?;
    u32::try_from(token_count).ok()
}

fn advertises_endpoint(advertised_model: &Value, harness_endpoint: &str) -> bool {
    advertises_string(advertised_model, "supported_endpoints", harness_endpoint)
}

/// Whether the model's `field_name` list holds `wanted_entry`; a missing or
/// malformed list holds nothing.
fn advertises_string(advertised_model: &Value, field_name: &str, wanted_entry: &str) -> bool {
    let Some(advertised_entries) = advertised_model.get(field_name).and_then(Value::as_array)
    else {
        return false;
    };
    for advertised_entry in advertised_entries {
        if advertised_entry.as_str() == Some(wanted_entry) {
            return true;
        }
    }
    false
}

/// Reads unique non-empty advertised `reasoning_efforts` when the model
/// advertises `supports_reasoning: true`; ignores malformed or duplicate
/// entries so generated harness configs never emit invalid variants.
fn advertised_reasoning_efforts(
    advertised_model: &Value,
    supports_reasoning: bool,
) -> Vec<String> {
    if !supports_reasoning {
        return Vec::new();
    }
    let Some(advertised_entries) = advertised_model
        .get("reasoning_efforts")
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let mut seen_efforts = HashSet::with_capacity(advertised_entries.len());
    let mut reasoning_efforts = Vec::with_capacity(advertised_entries.len());
    for advertised_entry in advertised_entries {
        let Some(effort_label) = advertised_entry
            .as_str()
            .map(str::trim)
            .filter(|label| !label.is_empty())
        else {
            continue;
        };
        if seen_efforts.insert(effort_label.to_owned()) {
            reasoning_efforts.push(effort_label.to_owned());
        }
    }
    reasoning_efforts
}

#[cfg(test)]
#[path = "chat_models_tests.rs"]
mod chat_models_tests;
