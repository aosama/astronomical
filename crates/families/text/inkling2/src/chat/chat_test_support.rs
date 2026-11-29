//! What the chat tests share: a small tokenizer and chat commands.
//!
//! The tokenizer fixture has one token per byte, so a test can name the
//! tokens of any text by hand, and the control tokens the format uses at
//! ids 256 and up. It is the pack's tokenizer in kind (byte-level BPE with
//! added control tokens), not in size.

use ipc_protocol::{ChatGenerationCommand, ChatMessage};

use super::chat_tokenizer::InklingChatTokenizer;

pub(super) const BYTE_LEVEL_TOKENIZER_JSON: &[u8] =
    include_bytes!("fixtures/byte_level_chat_tokenizer.json");

pub(super) const USER_MESSAGE_ID: u32 = 256;
pub(super) const MODEL_MESSAGE_ID: u32 = 257;
pub(super) const TEXT_CONTENT_ID: u32 = 260;
pub(super) const END_OF_SAMPLING_ID: u32 = 262;
pub(super) const THINKING_CONTENT_ID: u32 = 263;
pub(super) const END_OF_MESSAGE_ID: u32 = 264;
pub(super) const END_OF_TEXT_ID: u32 = 265;
pub(super) const INVOKE_TOOL_CONTENT_ID: u32 = 266;

pub(super) fn byte_level_tokenizer() -> InklingChatTokenizer {
    InklingChatTokenizer::from_json_bytes(BYTE_LEVEL_TOKENIZER_JSON)
        .expect("the tokenizer fixture loads")
}

/// One token per byte of `text`.
pub(super) fn byte_tokens(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

pub(super) fn user(content: &str) -> ChatMessage {
    ChatMessage::User {
        content: content.to_owned(),
        images: Vec::new(),
    }
}

pub(super) fn system(content: &str) -> ChatMessage {
    ChatMessage::System {
        content: content.to_owned(),
    }
}

pub(super) fn assistant(content: Option<&str>, reasoning_content: Option<&str>) -> ChatMessage {
    ChatMessage::Assistant {
        content: content.map(str::to_owned),
        reasoning_content: reasoning_content.map(str::to_owned),
        tool_calls: Vec::new(),
    }
}

/// A text request with the settings a client leaves at their defaults and
/// room for 64 reply tokens, built from the JSON the daemon sends.
pub(super) fn chat_command(messages: Vec<ChatMessage>) -> ChatGenerationCommand {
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
