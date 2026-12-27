//! A chat request as the pack's template reads it.
//!
//! The template decides how a conversation is written. This module decides
//! what it is given: which requests are refused before rendering, and how
//! text a person typed is kept from being read as structure.

use ipc_protocol::{
    ChatAssistantToolCall, ChatGenerationCommand, ChatImageInput, ChatMessage, ChatToolDefinition,
};
use model_discovery::families::inkling2::INKLING2_CAPABILITIES;
use serde_json::{Value, json};

use super::content_neutralising::{json_without_control_tokens, without_control_tokens};

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum ConversationRefusal {
    #[error("this model does not accept images yet")]
    Images,
    #[error("this model does not accept tools yet")]
    Tools,
    #[error("a declared tool's parameters could not be read as JSON")]
    ToolParameters,
    #[error("a tool call's arguments could not be read as a JSON object")]
    ToolCallArguments,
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
        if !chat_generation_command.tools.is_empty() {
            variables.push((
                "tools".to_owned(),
                declared_tools(&chat_generation_command.tools)?,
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
        ChatMessage::User { content, images } => user_message(content, images),
        ChatMessage::Assistant {
            content,
            reasoning_content,
            tool_calls,
        } => assistant_message(content.as_deref(), reasoning_content.as_deref(), tool_calls),
        ChatMessage::Tool {
            tool_call_id,
            content,
            images,
        } => tool_message(tool_call_id, content, images),
    }
}

fn user_message(content: &str, images: &[ChatImageInput]) -> Result<Value, ConversationRefusal> {
    let rendered_content = multimodal_content(content, images)?;
    Ok(json!({"role": "user", "content": rendered_content}))
}

fn multimodal_content(
    content: &str,
    images: &[ChatImageInput],
) -> Result<Value, ConversationRefusal> {
    if images.is_empty() {
        return Ok(json!(without_control_tokens(content)));
    }
    if !INKLING2_CAPABILITIES.images {
        return Err(ConversationRefusal::Images);
    }
    // One picture part per picture, which the template writes as one image
    // placeholder each, and then the text, as the Qwen family orders a
    // message's pictures before its words. A message of pictures alone
    // writes no empty text part.
    let mut content_parts = Vec::with_capacity(images.len() + 1);
    for _ in images {
        content_parts.push(json!({"type": "image"}));
    }
    if !content.is_empty() {
        content_parts.push(json!({"type": "text", "text": without_control_tokens(content)}));
    }
    Ok(json!(content_parts))
}

fn assistant_message(
    content: Option<&str>,
    reasoning_content: Option<&str>,
    tool_calls: &[ChatAssistantToolCall],
) -> Result<Value, ConversationRefusal> {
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
    if !tool_calls.is_empty() {
        assistant_message.insert(
            "tool_calls".to_owned(),
            json!(assistant_tool_calls(tool_calls)?),
        );
    }
    Ok(Value::Object(assistant_message))
}

fn tool_message(
    tool_call_id: &str,
    content: &str,
    images: &[ChatImageInput],
) -> Result<Value, ConversationRefusal> {
    if !INKLING2_CAPABILITIES.tool_calls {
        return Err(ConversationRefusal::Tools);
    }
    let rendered_content = multimodal_content(content, images)?;
    // The template names a tool response after the call that asked for it,
    // matching this id against the calls of the reply before it.
    Ok(json!({
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": rendered_content,
    }))
}

/// The declared functions as the template reads them, one object per tool
/// with its name, description and parameter schema. The daemon hands the
/// schema over as JSON text, so it is parsed here for the template to write
/// it as an object rather than as a string of JSON.
fn declared_tools(
    chat_tools: &[ChatToolDefinition],
) -> Result<minijinja::Value, ConversationRefusal> {
    let mut declared_tools = Vec::with_capacity(chat_tools.len());
    for chat_tool in chat_tools {
        let parameters: Value = serde_json::from_str(&chat_tool.parameters_json)
            .map_err(|_| ConversationRefusal::ToolParameters)?;
        // A client names its tools, and the template writes a tool's name
        // bare into the headers of the calls and responses that use it.
        declared_tools.push(json!({
            "name": without_control_tokens(&chat_tool.name),
            "description": chat_tool.description.as_deref().map(without_control_tokens),
            "parameters": json_without_control_tokens(parameters),
        }));
    }
    Ok(minijinja::Value::from(minijinja::value::Serde(
        declared_tools,
    )))
}

/// The calls an earlier reply made, as the template reads them: one entry
/// per call with its id, its function's name and the arguments as an
/// object. The daemon hands the arguments over as JSON text, so they are
/// parsed here; the template refuses to write them as a string, which
/// would teach the model to answer with stringified JSON.
fn assistant_tool_calls(
    tool_calls: &[ChatAssistantToolCall],
) -> Result<Vec<Value>, ConversationRefusal> {
    let mut template_tool_calls = Vec::with_capacity(tool_calls.len());
    for tool_call in tool_calls {
        template_tool_calls.push(template_tool_call(tool_call)?);
    }
    Ok(template_tool_calls)
}

fn template_tool_call(tool_call: &ChatAssistantToolCall) -> Result<Value, ConversationRefusal> {
    let arguments: Value = serde_json::from_str(&tool_call.function.arguments_json)
        .map_err(|_| ConversationRefusal::ToolCallArguments)?;
    if !arguments.is_object() {
        return Err(ConversationRefusal::ToolCallArguments);
    }
    // The function's name is written bare into the call's header and into
    // the header of the response that answers it.
    Ok(json!({
        "id": tool_call.id,
        "function": {
            "name": without_control_tokens(&tool_call.function.name),
            "arguments": json_without_control_tokens(arguments),
        },
    }))
}

#[cfg(test)]
#[path = "conversation_tests.rs"]
mod conversation_tests;
