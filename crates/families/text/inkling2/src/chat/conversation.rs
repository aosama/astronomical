//! A chat request as the pack's template reads it.
//!
//! The template decides how a conversation is written. This module decides
//! what it is given: which requests are refused before rendering, and how
//! text a person typed is kept from being read as structure.

use inkling2_discovery::INKLING2_CAPABILITIES;
use ipc_protocol::{
    ChatAssistantToolCall, ChatGenerationCommand, ChatImageInput, ChatMessage, ChatToolDefinition,
};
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
        } => tool_message(tool_call_id, content),
    }
}

fn user_message(content: &str, images: &[ChatImageInput]) -> Result<Value, ConversationRefusal> {
    if !INKLING2_CAPABILITIES.images && !images.is_empty() {
        return Err(ConversationRefusal::Images);
    }
    Ok(json!({"role": "user", "content": without_control_tokens(content)}))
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

fn tool_message(tool_call_id: &str, content: &str) -> Result<Value, ConversationRefusal> {
    if !INKLING2_CAPABILITIES.tool_calls {
        return Err(ConversationRefusal::Tools);
    }
    // The template names a tool response after the call that asked for it,
    // matching this id against the calls of the reply before it.
    Ok(json!({
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": without_control_tokens(content),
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

/// Every control token starts `<|`. Content that contains that pair would
/// be tokenized as structure, letting a message close itself and open
/// another, so the pair is rewritten while every other less-than sign is
/// kept.
fn without_control_tokens(untrusted_content: &str) -> String {
    untrusted_content.replace(CONTROL_TOKEN_OPENING, NEUTRAL_OPENING)
}

/// A JSON document from a client, with every key and string neutralised.
/// The template writes parameter schemas and call arguments with `tojson`,
/// which leaves `<|` as it is, so a string inside one could otherwise close
/// the message it sits in.
fn json_without_control_tokens(client_document: Value) -> Value {
    match client_document {
        Value::String(text) => Value::String(without_control_tokens(&text)),
        Value::Array(elements) => {
            let mut neutral_elements = Vec::with_capacity(elements.len());
            for element in elements {
                neutral_elements.push(json_without_control_tokens(element));
            }
            Value::Array(neutral_elements)
        }
        Value::Object(fields) => {
            let mut neutral_fields = serde_json::Map::with_capacity(fields.len());
            for (field_name, field_value) in fields {
                neutral_fields.insert(
                    without_control_tokens(&field_name),
                    json_without_control_tokens(field_value),
                );
            }
            Value::Object(neutral_fields)
        }
        scalar @ (Value::Null | Value::Bool(_) | Value::Number(_)) => scalar,
    }
}

#[cfg(test)]
#[path = "conversation_tests.rs"]
mod conversation_tests;
