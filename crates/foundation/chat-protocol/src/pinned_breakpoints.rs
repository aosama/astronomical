//! Translating `cache_control` prefix breakpoints into exact prompt token
//! offsets for Jinja-templated text models using `astro_ssd_prompt_cache`.
//!
//! Re-rendering each requested breakpoint prefix (at most
//! `MAX_PINNED_PREFIX_BREAKPOINTS`, currently 4) and verifying both text and
//! token prefix alignment against the full prompt guarantees every pinned
//! offset lands on an exact template boundary even when assistant reasoning
//! is stripped from earlier turns or images expand `<|image_pad|>` runs.

use chat_template::ChatTemplate;
use ipc_protocol::{ChatGenerationFailureReason, ChatPinnedPrefixBreakpoint};
use minijinja::Value;
use serde::Serialize;
use tokenizers::Tokenizer;

const PROBE_USER_SENTINEL: &str = "__astro_pinned_prefix_probe__";

/// Serializable chat message shape consumed by standard Hugging Face / Qwen
/// Jinja chat templates.
#[derive(Clone, Debug, Serialize)]
pub struct TemplateChatMessage {
    pub role: &'static str,
    pub content: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<serde_json::Value>,
}

/// Inputs required to translate message-level breakpoints into verified token
/// offsets on the rendered prompt.
pub struct PinnedBreakpointInputs<'a> {
    pub chat_template: &'a ChatTemplate,
    pub tokenizer: &'a Tokenizer,
    pub messages: &'a [TemplateChatMessage],
    pub image_counts_per_message: &'a [usize],
    pub image_token_counts: &'a [usize],
    pub image_pad_token_id: Option<u32>,
    pub template_tools: &'a [serde_json::Value],
    pub full_prompt_text: &'a str,
    pub full_token_ids: &'a [u32],
}

/// Expands each single `<|image_pad|>` placeholder token in `encoded_tokens`
/// into the corresponding image's post-spatial-merge visual token count.
pub fn expand_image_pad_tokens(
    encoded_tokens: &[u32],
    image_token_counts: &[usize],
    image_pad_token_id: Option<u32>,
) -> Result<Vec<u32>, ChatGenerationFailureReason> {
    if image_token_counts.is_empty() {
        return Ok(encoded_tokens.to_vec());
    }
    let Some(pad_token_id) = image_pad_token_id else {
        return Err(ChatGenerationFailureReason::invalid_request(
            "vision image pad token id is missing",
        ));
    };
    let mut expanded = Vec::with_capacity(encoded_tokens.len() + image_token_counts.len() * 256);
    let mut image_index = 0_usize;
    for &token_id in encoded_tokens {
        if token_id == pad_token_id {
            let Some(&image_token_count) = image_token_counts.get(image_index) else {
                return Err(ChatGenerationFailureReason::invalid_request(
                    "prompt emitted more image placeholders than attached images",
                ));
            };
            expanded.extend(std::iter::repeat_n(pad_token_id, image_token_count));
            image_index += 1;
        } else {
            expanded.push(token_id);
        }
    }
    if image_index != image_token_counts.len() {
        return Err(ChatGenerationFailureReason::invalid_request(
            "chat template did not emit placeholders for every attached image",
        ));
    }
    Ok(expanded)
}

/// Resolves caller-requested `cache_control` breakpoints into sorted, unique,
/// strictly interior prompt token offsets verified against `full_token_ids`.
#[must_use]
pub fn resolve_pinned_prefix_token_offsets(
    inputs: &PinnedBreakpointInputs<'_>,
    breakpoints: &[ChatPinnedPrefixBreakpoint],
) -> Vec<usize> {
    if breakpoints.is_empty() || inputs.full_token_ids.len() < 2 {
        return Vec::new();
    }
    let last_user_query_index = find_last_user_query_index(inputs.messages);
    let mut memoized_probe_suffix: Option<Option<String>> = None;
    let mut resolved_offsets = Vec::with_capacity(breakpoints.len());

    for breakpoint in breakpoints {
        let Some((prefix_text, prefix_image_count)) = render_breakpoint_prefix(
            inputs,
            breakpoint,
            last_user_query_index,
            &mut memoized_probe_suffix,
        ) else {
            continue;
        };
        if let Some(token_offset) =
            encode_verified_prefix_offset(inputs, &prefix_text, prefix_image_count)
        {
            resolved_offsets.push(token_offset);
        }
    }
    resolved_offsets.sort_unstable();
    resolved_offsets.dedup();
    resolved_offsets
}

fn render_breakpoint_prefix(
    inputs: &PinnedBreakpointInputs<'_>,
    breakpoint: &ChatPinnedPrefixBreakpoint,
    last_user_query_index: Option<usize>,
    memoized_probe_suffix: &mut Option<Option<String>>,
) -> Option<(String, usize)> {
    match breakpoint {
        ChatPinnedPrefixBreakpoint::ToolsPreamble => {
            let has_system = inputs
                .messages
                .first()
                .is_some_and(|message| message.role == "system");
            if !has_system && inputs.template_tools.is_empty() {
                return None;
            }
            let preamble_messages = if has_system {
                &inputs.messages[..1]
            } else {
                &[]
            };
            let prefix_text = render_prefix_with_probe_user(
                inputs.chat_template,
                preamble_messages,
                inputs.template_tools,
                memoized_probe_suffix,
            )?;
            Some((prefix_text, 0))
        }
        ChatPinnedPrefixBreakpoint::MessageEnd { message_index } => {
            let end_index = usize::from(*message_index);
            if end_index >= inputs.messages.len() {
                return None;
            }
            let prefix_messages = &inputs.messages[..=end_index];
            let prefix_image_count: usize = inputs
                .image_counts_per_message
                .get(..=end_index)?
                .iter()
                .sum();
            // Qwen3.5's template strips `reasoning_content` from assistant
            // turns at or before the last user query and rejects message lists
            // without a user query. Appending a probe user turn whenever the
            // prefix stops before `last_user_query_index` preserves both
            // invariants, then stripping that suffix recovers the exact prefix.
            let needs_probe_user =
                last_user_query_index.is_none_or(|last_idx| end_index < last_idx);
            let prefix_text = if needs_probe_user {
                render_prefix_with_probe_user(
                    inputs.chat_template,
                    prefix_messages,
                    inputs.template_tools,
                    memoized_probe_suffix,
                )?
            } else {
                render_messages_without_generation_prompt(
                    inputs.chat_template,
                    prefix_messages,
                    inputs.template_tools,
                )?
            };
            Some((prefix_text, prefix_image_count))
        }
    }
}

fn render_prefix_with_probe_user(
    chat_template: &ChatTemplate,
    prefix_messages: &[TemplateChatMessage],
    template_tools: &[serde_json::Value],
    memoized_probe_suffix: &mut Option<Option<String>>,
) -> Option<String> {
    let probe_suffix = memoized_probe_suffix
        .get_or_insert_with(|| {
            render_messages_without_generation_prompt(chat_template, &[probe_user_message()], &[])
        })
        .as_deref()?;
    let mut probed_messages = Vec::with_capacity(prefix_messages.len() + 1);
    probed_messages.extend_from_slice(prefix_messages);
    probed_messages.push(probe_user_message());
    let rendered =
        render_messages_without_generation_prompt(chat_template, &probed_messages, template_tools)?;
    rendered.strip_suffix(probe_suffix).map(str::to_owned)
}

fn render_messages_without_generation_prompt(
    chat_template: &ChatTemplate,
    messages: &[TemplateChatMessage],
    template_tools: &[serde_json::Value],
) -> Option<String> {
    let mut variables = vec![("add_generation_prompt".to_owned(), Value::from(false))];
    if !template_tools.is_empty() {
        variables.push((
            "tools".to_owned(),
            Value::from(minijinja::value::Serde(template_tools)),
        ));
    }
    chat_template
        .render_with_variables(messages, variables)
        .ok()
}

fn encode_verified_prefix_offset(
    inputs: &PinnedBreakpointInputs<'_>,
    prefix_text: &str,
    prefix_image_count: usize,
) -> Option<usize> {
    if prefix_text.is_empty() || !inputs.full_prompt_text.starts_with(prefix_text) {
        return None;
    }
    let prefix_image_token_counts = inputs.image_token_counts.get(..prefix_image_count)?;
    let encoded = inputs.tokenizer.encode(prefix_text, false).ok()?;
    let expanded = expand_image_pad_tokens(
        encoded.get_ids(),
        prefix_image_token_counts,
        inputs.image_pad_token_id,
    )
    .ok()?;
    let token_offset = expanded.len();
    if token_offset == 0 || token_offset >= inputs.full_token_ids.len() {
        return None;
    }
    inputs
        .full_token_ids
        .starts_with(&expanded)
        .then_some(token_offset)
}

fn probe_user_message() -> TemplateChatMessage {
    TemplateChatMessage {
        role: "user",
        content: serde_json::Value::String(PROBE_USER_SENTINEL.to_owned()),
        reasoning_content: None,
        tool_calls: Vec::new(),
    }
}

fn find_last_user_query_index(messages: &[TemplateChatMessage]) -> Option<usize> {
    for (message_index, message) in messages.iter().enumerate().rev() {
        if message.role != "user" {
            continue;
        }
        let text = extract_trimmed_message_text(&message.content);
        let is_tool_response =
            text.starts_with("<tool_response>") && text.ends_with("</tool_response>");
        if !is_tool_response {
            return Some(message_index);
        }
    }
    None
}

fn extract_trimmed_message_text(content: &serde_json::Value) -> String {
    match content {
        serde_json::Value::String(text) => text.trim().to_owned(),
        serde_json::Value::Array(parts) => {
            let mut combined = String::new();
            for part in parts {
                if let Some(text) = part.get("text").and_then(serde_json::Value::as_str) {
                    combined.push_str(text);
                }
            }
            combined.trim().to_owned()
        }
        _ => String::new(),
    }
}

#[cfg(test)]
#[path = "pinned_breakpoints_tests.rs"]
mod pinned_breakpoints_tests;
