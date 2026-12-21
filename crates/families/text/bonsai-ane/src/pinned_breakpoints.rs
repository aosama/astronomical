//! Translating `cache_control` prefix breakpoints into exact prompt token
//! offsets for pure-ANE Bonsai `astro_ssd_prompt_cache` pinning.
//!
//! `BonsaiAneGenerationProcessor` renders prompts through the bundle's Jinja
//! chat template rather than a hardcoded renderer. Re-rendering each requested
//! breakpoint prefix (at most `MAX_PINNED_PREFIX_BREAKPOINTS`, currently 4)
//! and verifying both text and token prefix alignment against the full prompt
//! guarantees every pinned offset lands on an exact template boundary even
//! when assistant reasoning is stripped from earlier turns or images expand
//! `<|image_pad|>` runs.

use chat_template::ChatTemplate;
use ipc_protocol::ChatPinnedPrefixBreakpoint;
use minijinja::Value;
use text_generation::ProcessedImage;
use tokenizers::Tokenizer;

use crate::chat::{TemplateMessage, expand_image_pad_tokens};

const PROBE_USER_SENTINEL: &str = "__astro_pinned_prefix_probe__";

/// Inputs required to translate message-level breakpoints into verified token
/// offsets on the rendered prompt.
pub(crate) struct PinnedBreakpointInputs<'a> {
    pub chat_template: &'a ChatTemplate,
    pub tokenizer: &'a Tokenizer,
    pub messages: &'a [TemplateMessage],
    pub image_counts_per_message: &'a [usize],
    pub processed_images: &'a [ProcessedImage],
    pub image_pad_token_id: Option<u32>,
    pub template_tools: &'a [serde_json::Value],
    pub full_prompt_text: &'a str,
    pub full_token_ids: &'a [u32],
}

/// Resolves caller-requested `cache_control` breakpoints into sorted, unique,
/// strictly interior prompt token offsets verified against `full_token_ids`.
pub(crate) fn resolve_pinned_prefix_token_offsets(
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
    prefix_messages: &[TemplateMessage],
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
    messages: &[TemplateMessage],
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
    let prefix_images = inputs.processed_images.get(..prefix_image_count)?;
    let encoded = inputs.tokenizer.encode(prefix_text, false).ok()?;
    let expanded =
        expand_image_pad_tokens(encoded.get_ids(), prefix_images, inputs.image_pad_token_id)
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

fn probe_user_message() -> TemplateMessage {
    TemplateMessage {
        role: "user",
        content: serde_json::Value::String(PROBE_USER_SENTINEL.to_owned()),
        reasoning_content: None,
        tool_calls: Vec::new(),
    }
}

fn find_last_user_query_index(messages: &[TemplateMessage]) -> Option<usize> {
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
mod tests;
