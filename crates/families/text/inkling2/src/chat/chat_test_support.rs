//! What the chat tests share: a small tokenizer, the published pack's chat
//! template and chat commands.
//!
//! The tokenizer fixture has one token per byte, so a test can name the
//! tokens of any text by hand, and the control tokens the format uses at
//! ids 256 and up. It is the pack's tokenizer in kind (byte-level BPE with
//! added control tokens), not in size.

use ipc_protocol::{
    ChatAssistantToolCall, ChatAssistantToolFunction, ChatGenerationCommand, ChatMessage,
    ChatToolDefinition,
};

use chat_protocol::ChatTemplate;

use super::chat_format::Inkling2ChatFormat;

const BYTE_LEVEL_TOKENIZER_JSON: &[u8] = include_bytes!("fixtures/byte_level_chat_tokenizer.json");
/// The first published pack's chat template, as test input.
const PUBLISHED_CHAT_TEMPLATE: &str = include_str!("fixtures/chat_template.jinja");

pub(crate) const USER_MESSAGE_ID: u32 = 256;
pub(crate) const MODEL_MESSAGE_ID: u32 = 257;
pub(crate) const TEXT_CONTENT_ID: u32 = 260;
pub(crate) const END_OF_SAMPLING_ID: u32 = 262;
pub(crate) const THINKING_CONTENT_ID: u32 = 263;
pub(crate) const END_OF_MESSAGE_ID: u32 = 264;
pub(crate) const END_OF_TEXT_ID: u32 = 265;
pub(crate) const INVOKE_TOOL_CONTENT_ID: u32 = 266;
/// The image placeholder, which the fixture tokenizer has as an ordinary
/// added token, as the published tokenizer does.
pub(crate) const IMAGE_PLACEHOLDER_ID: u32 = 267;

pub(crate) fn byte_level_chat_format() -> Inkling2ChatFormat {
    let template = ChatTemplate::from_source(PUBLISHED_CHAT_TEMPLATE.to_owned(), Vec::new())
        .expect("the published template parses");
    Inkling2ChatFormat::from_parts(BYTE_LEVEL_TOKENIZER_JSON, template)
        .expect("the tokenizer fixture loads")
}

/// One token per byte of `text`.
pub(crate) fn byte_tokens(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

pub(crate) fn user(content: &str) -> ChatMessage {
    ChatMessage::User {
        content: content.to_owned(),
        images: Vec::new(),
    }
}

pub(crate) fn system(content: &str) -> ChatMessage {
    ChatMessage::System {
        content: content.to_owned(),
    }
}

pub(crate) fn assistant(content: Option<&str>, reasoning_content: Option<&str>) -> ChatMessage {
    ChatMessage::Assistant {
        content: content.map(str::to_owned),
        reasoning_content: reasoning_content.map(str::to_owned),
        tool_calls: Vec::new(),
    }
}

/// An assistant message that made one tool call in an earlier turn.
pub(crate) fn assistant_tool_call(
    tool_call_id: &str,
    function_name: &str,
    arguments_json: &str,
) -> ChatMessage {
    ChatMessage::Assistant {
        content: None,
        reasoning_content: None,
        tool_calls: vec![ChatAssistantToolCall {
            id: tool_call_id.to_owned(),
            function: ChatAssistantToolFunction {
                name: function_name.to_owned(),
                arguments_json: arguments_json.to_owned(),
            },
        }],
    }
}

/// The result of a tool call in an earlier turn.
pub(crate) fn tool_response(tool_call_id: &str, content: &str) -> ChatMessage {
    ChatMessage::Tool {
        tool_call_id: tool_call_id.to_owned(),
        content: content.to_owned(),
        images: Vec::new(),
    }
}

/// A function the model may ask to be run.
pub(crate) fn declared_tool(function_name: &str, parameters_json: &str) -> ChatToolDefinition {
    ChatToolDefinition {
        name: function_name.to_owned(),
        description: None,
        parameters_json: parameters_json.to_owned(),
    }
}

/// A text request with the settings a client leaves at their defaults and
/// room for 64 reply tokens, built from the JSON the daemon sends.
pub(crate) fn chat_command(messages: Vec<ChatMessage>) -> ChatGenerationCommand {
    serde_json::from_value(serde_json::json!({
        "request_id": 7,
        "model": "publisher/pack",
        "messages": messages,
        "tools": [],
        "tool_choice": {"kind": "auto"},
        "settings": {
            "max_output_tokens": 64,
            "temperature_thousandths": null,
            "top_p_thousandths": null,
            "seed": null,
        },
    }))
    .expect("the chat command is well formed")
}

/// Writes the tokenizer and the chat template into a pack folder.
#[cfg(feature = "direct-mlx")]
pub(crate) fn write_chat_format_files(pack_directory: &std::path::Path) {
    std::fs::write(
        pack_directory.join("tokenizer.json"),
        BYTE_LEVEL_TOKENIZER_JSON,
    )
    .expect("the tokenizer is written");
    std::fs::write(
        pack_directory.join("chat_template.jinja"),
        PUBLISHED_CHAT_TEMPLATE,
    )
    .expect("the chat template is written");
}
