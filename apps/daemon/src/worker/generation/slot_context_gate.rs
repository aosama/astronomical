//! Context-aware admission gate for concurrent large-context chat slots (#3620).
//!
//! Parallel slot sizing in `memory_policy::parallel_slots` prices secondary
//! slots for short turns (`DEFAULT_SECONDARY_SLOT_CONTEXT_TOKENS = 4_096`
//! tokens). When two large-context agent threads (e.g., 100K–200K tokens each)
//! overlap, running both concurrently inside the worker doubles
//! `astro_decoder_state_cache` pressure, forces `astro_expert_cache` eviction,
//! and sends multi-hundred-KB IPC frames back-to-back during active GPU
//! prefill.
//!
//! Because the daemon does not hold a model tokenizer, this module estimates
//! each chat request's prompt footprint from its UTF-8 text and inline image
//! count. Requests above [`LARGE_CONTEXT_CONCURRENT_SLOT_THRESHOLD_TOKENS`]
//! acquire a single daemon-side large-context permit so overlapping long
//! conversations serialize cleanly through the FIFO queue and reuse the
//! `astro_ssd_prompt_cache`, while short sidecar requests (such as title or
//! summary turns) continue interleaving in secondary slots without waiting.

use ipc_protocol::{
    ChatGenerationCommand, ChatMessage, ChatToolDefinition, StructuredGenerationConstraint,
};

use crate::worker::loop_types::ChatWork;

/// Conservative UTF-8 bytes-per-token divisor for prompt-size estimation.
///
/// English prose averages ~4 UTF-8 bytes/token and code/JSON averages ~3.3–3.8
/// bytes/token; ceiling division by 4 stays monotonic and avoids false
/// positives on small chat turns with moderate tool schemas.
pub(crate) const ESTIMATED_UTF8_BYTES_PER_TOKEN: u64 = 4;

/// Estimated prompt token footprint per inline image attachment.
pub(crate) const ESTIMATED_TOKENS_PER_IMAGE: u64 = 1_024;

/// Estimated prompt token threshold above which concurrent chat `Generate`
/// requests serialize behind the daemon's single large-context slot permit.
///
/// Set to `2 * DEFAULT_SECONDARY_SLOT_CONTEXT_TOKENS` (`2 * 4_096 = 8_192`,
/// matching `memory_policy::parallel_slots::slot_budget`) so short and medium
/// turns with declared tool definitions still share parallel slots while
/// long-context threads never collide on `astro_decoder_state_cache`.
pub(crate) const LARGE_CONTEXT_CONCURRENT_SLOT_THRESHOLD_TOKENS: u64 = 8_192;

/// Estimates the prompt token count of one chat generation command without
/// requiring a model tokenizer in the daemon.
#[must_use]
pub(crate) fn estimated_prompt_tokens(chat_command: &ChatGenerationCommand) -> u64 {
    let mut prompt_utf8_bytes = 0_u64;
    let mut inline_image_count = 0_u64;
    let should_count_reasoning = chat_command.settings.preserve_thinking;

    for message in &chat_command.messages {
        let (message_bytes, message_images) =
            message_prompt_footprint(message, should_count_reasoning);
        prompt_utf8_bytes = prompt_utf8_bytes.saturating_add(message_bytes);
        inline_image_count = inline_image_count.saturating_add(message_images);
    }
    for tool_definition in &chat_command.tools {
        prompt_utf8_bytes =
            prompt_utf8_bytes.saturating_add(tool_definition_utf8_bytes(tool_definition));
    }
    if let Some(constraint) = chat_command.structured_generation.as_ref() {
        prompt_utf8_bytes =
            prompt_utf8_bytes.saturating_add(structured_constraint_utf8_bytes(constraint));
    }

    let text_tokens = prompt_utf8_bytes.div_ceil(ESTIMATED_UTF8_BYTES_PER_TOKEN);
    let image_tokens = inline_image_count.saturating_mul(ESTIMATED_TOKENS_PER_IMAGE);
    text_tokens.saturating_add(image_tokens)
}

/// Returns whether this chat request must acquire the daemon's single
/// large-context slot permit before claiming a concurrent generation slot.
///
/// `ChatWork::CountPromptTokens` already acquires all `ACTIVE_GENERATION_SLOTS`
/// permits exclusively, so it never takes the large-context slot permit.
#[must_use]
pub(crate) fn requires_large_context_slot(
    chat_command: &ChatGenerationCommand,
    chat_work: ChatWork,
) -> bool {
    if chat_work != ChatWork::Generate {
        return false;
    }
    estimated_prompt_tokens(chat_command) > LARGE_CONTEXT_CONCURRENT_SLOT_THRESHOLD_TOKENS
}

fn message_prompt_footprint(message: &ChatMessage, should_count_reasoning: bool) -> (u64, u64) {
    match message {
        ChatMessage::System { content } => (content.len() as u64, 0),
        ChatMessage::User { content, images } => (content.len() as u64, images.len() as u64),
        ChatMessage::Assistant {
            content,
            reasoning_content,
            tool_calls,
        } => {
            let mut assistant_bytes = content.as_deref().map_or(0_u64, |text| text.len() as u64);
            if should_count_reasoning {
                assistant_bytes = assistant_bytes.saturating_add(
                    reasoning_content
                        .as_deref()
                        .map_or(0_u64, |reasoning| reasoning.len() as u64),
                );
            }
            for tool_call in tool_calls {
                assistant_bytes = assistant_bytes
                    .saturating_add(tool_call.id.len() as u64)
                    .saturating_add(tool_call.function.name.len() as u64)
                    .saturating_add(tool_call.function.arguments_json.len() as u64);
            }
            (assistant_bytes, 0)
        }
        ChatMessage::Tool {
            tool_call_id,
            content,
            images,
        } => (
            (tool_call_id.len() as u64).saturating_add(content.len() as u64),
            images.len() as u64,
        ),
    }
}

fn tool_definition_utf8_bytes(tool_definition: &ChatToolDefinition) -> u64 {
    (tool_definition.name.len() as u64)
        .saturating_add(
            tool_definition
                .description
                .as_deref()
                .map_or(0_u64, |description| description.len() as u64),
        )
        .saturating_add(tool_definition.parameters_json.len() as u64)
}

fn structured_constraint_utf8_bytes(constraint: &StructuredGenerationConstraint) -> u64 {
    match constraint {
        StructuredGenerationConstraint::JsonObject => 0,
        StructuredGenerationConstraint::JsonSchema { schema_json } => schema_json.len() as u64,
        StructuredGenerationConstraint::Choice { choices } => {
            choices.iter().fold(0_u64, |accumulated_bytes, choice| {
                accumulated_bytes.saturating_add(choice.len() as u64)
            })
        }
        StructuredGenerationConstraint::Regex { pattern } => pattern.len() as u64,
    }
}

#[cfg(test)]
#[path = "slot_context_gate_tests.rs"]
mod slot_context_gate_tests;
