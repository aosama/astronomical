//! Shared chat request-limit validation, `WorkerEvent::Ready` assembly, and
//! EOS token discovery for text families.

use std::fs;
use std::path::Path;

use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationFailureReason, ChatModelCapabilities, WorkerEvent,
};
use tokenizers::Tokenizer;

/// Context window and output-token limits advertised and enforced by a loaded
/// chat model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChatRequestLimits {
    pub context_window: u32,
    pub max_output_tokens: u32,
}

/// Validates output-token bounds and structured-generation rejection for chat
/// families that do not yet support constrained grammar decoding.
pub fn validate_unstructured_chat_request_limits(
    request_limits: ChatRequestLimits,
    command: &ChatGenerationCommand,
    model_label: &str,
) -> Result<(), ChatGenerationFailureReason> {
    if command.structured_generation.is_some() {
        return Err(ChatGenerationFailureReason::invalid_request(format!(
            "this {model_label} does not support structured generation yet"
        )));
    }
    if let Some(requested_output) = command.settings.max_output_tokens
        && u32::from(requested_output) > request_limits.max_output_tokens
    {
        return Err(ChatGenerationFailureReason::invalid_request(format!(
            "requested output limit ({requested_output}) exceeds the loaded {model_label} maximum of {} tokens",
            request_limits.max_output_tokens
        )));
    }
    Ok(())
}

/// Resolves the runtime output-token budget against the loaded model's context
/// window and capability ceiling.
///
/// An explicit cap (`Some(cap)`) must fit alongside `prompt_token_count` inside
/// `request_limits.context_window`. Omitting the cap (`None`) requires only
/// room for at least one generated token (`prompt_token_count < context_window`)
/// and budgets the remaining context window clamped to
/// `request_limits.max_output_tokens` and `u16::MAX`.
pub fn resolve_effective_output_token_budget(
    request_limits: ChatRequestLimits,
    prompt_token_count: usize,
    requested_output_tokens: Option<u16>,
) -> Result<u16, ChatGenerationFailureReason> {
    if let Some(explicit_output_tokens) = requested_output_tokens {
        validate_context_window(request_limits, prompt_token_count, explicit_output_tokens)?;
        return Ok(explicit_output_tokens);
    }
    let context_window = request_limits.context_window as usize;
    if prompt_token_count >= context_window {
        let minimum_total_tokens = prompt_token_count.saturating_add(1);
        return Err(ChatGenerationFailureReason::ContextLengthExceeded {
            actual_total_context_tokens: u32::try_from(minimum_total_tokens).unwrap_or(u32::MAX),
            maximum_context_tokens: request_limits.context_window,
        });
    }
    let remaining_context_tokens = context_window - prompt_token_count;
    let effective_budget = remaining_context_tokens
        .min(request_limits.max_output_tokens as usize)
        .min(usize::from(u16::MAX));
    Ok(u16::try_from(effective_budget).unwrap_or(u16::MAX))
}

/// Validates that `prompt_token_count + requested_output_tokens` fits within
/// `request_limits.context_window`.
pub fn validate_context_window(
    request_limits: ChatRequestLimits,
    prompt_token_count: usize,
    requested_output_tokens: u16,
) -> Result<(), ChatGenerationFailureReason> {
    let total_tokens = prompt_token_count.saturating_add(usize::from(requested_output_tokens));
    if total_tokens > request_limits.context_window as usize {
        return Err(ChatGenerationFailureReason::ContextLengthExceeded {
            actual_total_context_tokens: u32::try_from(total_tokens).unwrap_or(u32::MAX),
            maximum_context_tokens: request_limits.context_window,
        });
    }
    Ok(())
}

/// Builds the `WorkerEvent::Ready` announcement for a chat model family.
#[must_use]
pub fn ready_chat_worker_event(
    model_id: &str,
    request_limits: ChatRequestLimits,
    supports_reasoning: bool,
    supports_tool_calls: bool,
    has_vision: bool,
) -> WorkerEvent {
    WorkerEvent::Ready {
        model_id: model_id.to_owned(),
        capabilities: ChatModelCapabilities {
            supports_reasoning,
            supports_tool_calls,
            has_vision,
            max_input_tokens: request_limits.context_window.saturating_sub(1),
            max_output_tokens: request_limits.max_output_tokens,
            context_window: request_limits.context_window,
            reasoning_efforts: Vec::new(),
            default_reasoning_effort: None,
        }
        .into(),
    }
}

/// Reads EOS token IDs from `generation_config.json` in `model_directory` and
/// appends any `fallback_special_tokens` present in `tokenizer` without
/// duplicates.
#[must_use]
pub fn read_eos_token_ids(
    model_directory: &Path,
    tokenizer: &Tokenizer,
    fallback_special_tokens: &[&str],
) -> Vec<u32> {
    let mut eos_ids = Vec::new();
    if let Ok(text) = fs::read_to_string(model_directory.join("generation_config.json"))
        && let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&text)
    {
        collect_json_token_ids(&parsed["eos_token_id"], &mut eos_ids);
    }
    for &special_token in fallback_special_tokens {
        if let Some(token_id) = tokenizer.token_to_id(special_token)
            && !eos_ids.contains(&token_id)
        {
            eos_ids.push(token_id);
        }
    }
    eos_ids
}

fn collect_json_token_ids(
    eos_token_json: &serde_json::Value,
    collected_eos_token_ids: &mut Vec<u32>,
) {
    if let Some(single_token_id) = eos_token_json
        .as_u64()
        .and_then(|token_id| u32::try_from(token_id).ok())
    {
        if !collected_eos_token_ids.contains(&single_token_id) {
            collected_eos_token_ids.push(single_token_id);
        }
    } else if let Some(token_array) = eos_token_json.as_array() {
        for element in token_array {
            if let Some(token_id) = element
                .as_u64()
                .and_then(|raw_id| u32::try_from(raw_id).ok())
                && !collected_eos_token_ids.contains(&token_id)
            {
                collected_eos_token_ids.push(token_id);
            }
        }
    }
}

#[cfg(test)]
#[path = "request_limits_tests.rs"]
mod request_limits_tests;
