//! A chat request as the pack's template reads it.
//!
//! The template decides how a conversation is written. This module decides
//! what it is given: which requests are refused before rendering, and how
//! text a person typed is kept from being read as structure.

use inkling2_discovery::INKLING2_CAPABILITIES;
use ipc_protocol::{ChatGenerationCommand, ChatMessage};
use serde_json::{Value, json};

/// The opening of every control token.
const CONTROL_TOKEN_OPENING: &str = "<|";
/// What the opening is rewritten to inside content.
const NEUTRAL_OPENING: &str = "&lt;|";

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum ConversationRefusal {
    #[error("this model does not accept images yet")]
    Images,
    #[error("this model does not accept tools yet")]
    Tools,
}

/// What the template is rendered with.
#[derive(Debug, PartialEq)]
pub(crate) struct TemplateConversation {
    pub(crate) messages: Vec<Value>,
    /// Variables beside the messages, by the names the template reads.
    pub(crate) variables: Vec<(String, minijinja::Value)>,
}

impl TemplateConversation {
    pub(crate) fn of(
        chat_generation_command: &ChatGenerationCommand,
    ) -> Result<Self, ConversationRefusal> {
        if !INKLING2_CAPABILITIES.tool_calls && !chat_generation_command.tools.is_empty() {
            return Err(ConversationRefusal::Tools);
        }
        let mut messages = Vec::with_capacity(chat_generation_command.messages.len());
        for chat_message in &chat_generation_command.messages {
            messages.push(template_message(chat_message)?);
        }
        let mut variables = Vec::new();
        // A thinking budget of zero asks for no reasoning. Any other request
        // leaves the effort to the template's own default.
        if chat_generation_command.settings.thinking_budget == Some(0) {
            variables.push((
                "reasoning_effort".to_owned(),
                minijinja::Value::from("none"),
            ));
        }
        Ok(Self {
            messages,
            variables,
        })
    }
}

fn template_message(chat_message: &ChatMessage) -> Result<Value, ConversationRefusal> {
    match chat_message {
        ChatMessage::System { content } => Ok(json!({
            "role": "system",
            "content": without_control_tokens(content),
        })),
        ChatMessage::User { content, images } => {
            if !INKLING2_CAPABILITIES.images && !images.is_empty() {
                return Err(ConversationRefusal::Images);
            }
            Ok(json!({"role": "user", "content": without_control_tokens(content)}))
        }
        ChatMessage::Assistant {
            content,
            reasoning_content,
            tool_calls,
        } => {
            if !INKLING2_CAPABILITIES.tool_calls && !tool_calls.is_empty() {
                return Err(ConversationRefusal::Tools);
            }
            let mut assistant_message = serde_json::Map::new();
            assistant_message.insert("role".to_owned(), json!("assistant"));
            if let Some(text) = content {
                assistant_message.insert("content".to_owned(), json!(without_control_tokens(text)));
            }
            if let Some(reasoning) = reasoning_content {
                assistant_message.insert(
                    "reasoning_content".to_owned(),
                    json!(without_control_tokens(reasoning)),
                );
            }
            Ok(Value::Object(assistant_message))
        }
        ChatMessage::Tool { .. } => Err(ConversationRefusal::Tools),
    }
}

/// Every control token starts `<|`. Content that contains that pair would
/// be tokenized as structure, letting a message close itself and open
/// another, so the pair is rewritten while every other less-than sign is
/// kept.
fn without_control_tokens(untrusted_content: &str) -> String {
    untrusted_content.replace(CONTROL_TOKEN_OPENING, NEUTRAL_OPENING)
}

#[cfg(test)]
#[path = "conversation_tests.rs"]
mod conversation_tests;
