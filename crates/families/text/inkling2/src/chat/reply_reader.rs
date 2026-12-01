//! Turns the model's reply tokens into text, reasoning and tool calls.
//!
//! The model writes its own message headers. A reply is one or more
//! messages, each a role token, an optional name, a content token, the
//! content and an end token. Reasoning and text are passed on as they are
//! written. A tool call is a message whose content token is the invoke-tool
//! one: the name between the role token and the content token names the
//! function, and the content is one JSON document naming the function and
//! its arguments. The call is emitted complete when the message closes,
//! because half of one is not a call the caller could run.

use ipc_protocol::ChatGenerationOutput;
use serde_json::Value;

use super::chat_format::{Inkling2ChatFormat, Inkling2ChatFormatError};

/// What the tokens being read belong to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReplyChannel {
    /// No message is open.
    BetweenMessages,
    /// A message has opened and has not yet named its content. The tokens
    /// in between name the message, which only a tool call needs.
    Header,
    Reasoning,
    Text,
    /// A tool call's JSON document is being read.
    ToolCall,
    /// A message whose content this engine does not pass on.
    Dropped,
}

/// Reads one request's reply as it is written.
#[derive(Clone, Debug)]
pub struct Inkling2ReplyReader {
    channel: ReplyChannel,
    /// Content tokens read but not yet emitted, because they end inside a
    /// character.
    undecoded_token_ids: Vec<u32>,
    /// The tokens between a model message's role token and its content
    /// token. A tool call's function name is read out of them; every other
    /// kind of message does not need its name.
    pending_name_token_ids: Vec<u32>,
    /// The tokens of an open tool call's JSON document, read as one when
    /// the message closes.
    pending_tool_call_payload_token_ids: Vec<u32>,
    /// The index the next completed tool call takes. A reply's calls are
    /// numbered from zero without gaps, which the worker checks.
    next_tool_call_index: u16,
}

impl Default for Inkling2ReplyReader {
    fn default() -> Self {
        Self {
            channel: ReplyChannel::BetweenMessages,
            undecoded_token_ids: Vec::new(),
            pending_name_token_ids: Vec::new(),
            pending_tool_call_payload_token_ids: Vec::new(),
            next_tool_call_index: 0,
        }
    }
}

impl Inkling2ReplyReader {
    /// Reads one reply token and returns what it adds to the reply.
    pub(crate) fn push_token(
        &mut self,
        chat_format: &Inkling2ChatFormat,
        generated_token_id: u32,
    ) -> Result<Vec<ChatGenerationOutput>, Inkling2ChatFormatError> {
        if chat_format.is_special_token(generated_token_id) {
            let closed_outputs = self.close_open_message(chat_format, generated_token_id)?;
            self.channel = self.channel_after_control_token(chat_format, generated_token_id);
            return Ok(closed_outputs);
        }
        match self.channel {
            // The name between the role token and the content token, held
            // until the content token says what the name names.
            ReplyChannel::Header => {
                self.pending_name_token_ids.push(generated_token_id);
                Ok(Vec::new())
            }
            ReplyChannel::ToolCall => {
                self.pending_tool_call_payload_token_ids
                    .push(generated_token_id);
                Ok(Vec::new())
            }
            ReplyChannel::Dropped => Ok(Vec::new()),
            // Content with no header: the model skipped its own framing, and
            // dropping what it says would lose the reply.
            ReplyChannel::BetweenMessages => {
                self.channel = ReplyChannel::Text;
                self.push_content_token(chat_format, generated_token_id)
            }
            ReplyChannel::Reasoning | ReplyChannel::Text => {
                self.push_content_token(chat_format, generated_token_id)
            }
        }
    }

    /// Emits content still held back when the reply ends.
    pub(crate) fn finish(
        &mut self,
        chat_format: &Inkling2ChatFormat,
    ) -> Result<Vec<ChatGenerationOutput>, Inkling2ChatFormatError> {
        // A tool call cut off before its message closes has no complete
        // document to read; its name and payload are dropped with it.
        self.pending_name_token_ids.clear();
        self.pending_tool_call_payload_token_ids.clear();
        self.take_undecoded_content(chat_format)
    }

    /// Emits what the message being closed held, before the control token
    /// opens the next state. An end token closes content or completes a
    /// tool call; a content token closes a name or nothing.
    fn close_open_message(
        &mut self,
        chat_format: &Inkling2ChatFormat,
        control_token_id: u32,
    ) -> Result<Vec<ChatGenerationOutput>, Inkling2ChatFormatError> {
        let control_token_ids = chat_format.control_token_ids();
        match self.channel {
            // Only a token that ends the message completes the call; a
            // stray control token inside the document is skipped, as it is
            // inside text.
            ReplyChannel::ToolCall
                if control_token_id == control_token_ids.end_of_message
                    || control_token_id == control_token_ids.model_message =>
            {
                self.complete_tool_call(chat_format)
            }
            ReplyChannel::ToolCall => Ok(Vec::new()),
            ReplyChannel::Header => {
                // The name is kept only for the invoke-tool content token,
                // which reads it as the function's name next.
                if control_token_id != control_token_ids.invoke_tool_json {
                    self.pending_name_token_ids.clear();
                }
                Ok(Vec::new())
            }
            ReplyChannel::BetweenMessages | ReplyChannel::Dropped => Ok(Vec::new()),
            ReplyChannel::Reasoning | ReplyChannel::Text => {
                self.take_undecoded_content(chat_format)
            }
        }
    }

    fn channel_after_control_token(
        &mut self,
        chat_format: &Inkling2ChatFormat,
        control_token_id: u32,
    ) -> ReplyChannel {
        let control_token_ids = chat_format.control_token_ids();
        if control_token_id == control_token_ids.model_message {
            self.pending_name_token_ids.clear();
            return ReplyChannel::Header;
        }
        if control_token_id == control_token_ids.end_of_message {
            return ReplyChannel::BetweenMessages;
        }
        if self.channel != ReplyChannel::Header {
            // A stray control token inside content changes nothing.
            return self.channel;
        }
        if control_token_id == control_token_ids.invoke_tool_json {
            // The name read so far is the function the message invokes.
            return ReplyChannel::ToolCall;
        }
        self.pending_name_token_ids.clear();
        if control_token_id == control_token_ids.thinking_content {
            ReplyChannel::Reasoning
        } else if control_token_id == control_token_ids.text_content {
            ReplyChannel::Text
        } else {
            ReplyChannel::Dropped
        }
    }

    /// Reads the tool call whose document has just closed: the function
    /// named in the header, and the arguments under the payload's `args`.
    fn complete_tool_call(
        &mut self,
        chat_format: &Inkling2ChatFormat,
    ) -> Result<Vec<ChatGenerationOutput>, Inkling2ChatFormatError> {
        let payload_token_ids = std::mem::take(&mut self.pending_tool_call_payload_token_ids);
        let header_name_token_ids = std::mem::take(&mut self.pending_name_token_ids);
        let payload_text = decode_held_tokens(chat_format, &payload_token_ids)?;
        let header_name = decode_held_tokens(chat_format, &header_name_token_ids)?;
        let Some((function_name, arguments_json)) = read_tool_call(&header_name, &payload_text)
        else {
            return Ok(Vec::new());
        };
        let tool_call_index = self.next_tool_call_index;
        let Some(following_tool_call_index) = tool_call_index.checked_add(1) else {
            // A reply runs out of positions long before its calls run out
            // of indexes; a call that cannot be numbered is dropped rather
            // than numbered out of order, which the worker refuses.
            return Ok(Vec::new());
        };
        self.next_tool_call_index = following_tool_call_index;
        Ok(vec![ChatGenerationOutput::ToolCall {
            tool_call_index,
            function_name,
            arguments_json,
        }])
    }

    fn push_content_token(
        &mut self,
        chat_format: &Inkling2ChatFormat,
        content_token_id: u32,
    ) -> Result<Vec<ChatGenerationOutput>, Inkling2ChatFormatError> {
        self.undecoded_token_ids.push(content_token_id);
        let decoded = chat_format.decode(&self.undecoded_token_ids)?;
        // A token may end in the middle of a character, which decodes to
        // the replacement character. The next token completes it.
        if decoded.ends_with(char::REPLACEMENT_CHARACTER) {
            return Ok(Vec::new());
        }
        self.undecoded_token_ids.clear();
        Ok(self.content_output(decoded))
    }

    /// What is still undecoded when a message closes. A character cut off
    /// there stays cut off, so it is emitted as it decodes.
    fn take_undecoded_content(
        &mut self,
        chat_format: &Inkling2ChatFormat,
    ) -> Result<Vec<ChatGenerationOutput>, Inkling2ChatFormatError> {
        if self.undecoded_token_ids.is_empty() {
            return Ok(Vec::new());
        }
        let decoded = chat_format.decode(&self.undecoded_token_ids)?;
        self.undecoded_token_ids.clear();
        Ok(self.content_output(decoded))
    }

    fn content_output(&self, text: String) -> Vec<ChatGenerationOutput> {
        if text.is_empty() {
            return Vec::new();
        }
        match self.channel {
            ReplyChannel::Reasoning => vec![ChatGenerationOutput::Reasoning { text }],
            ReplyChannel::Text => vec![ChatGenerationOutput::Text { text }],
            ReplyChannel::BetweenMessages
            | ReplyChannel::Header
            | ReplyChannel::ToolCall
            | ReplyChannel::Dropped => Vec::new(),
        }
    }
}

/// Reads one tool call out of its header name and its JSON document,
/// returning the function name and the arguments as their JSON text. The
/// published template writes the function name twice, in the header and in
/// the document's `name` field, so the header is the declaration and the
/// document names the call only when the header named nothing. A document
/// that does not read as a call is dropped, not passed on: its tokens were
/// written inside the tool-call structure, so they are not visible text,
/// and a call without a function or without an arguments object is not one
/// the caller could run.
fn read_tool_call(header_name: &str, payload_text: &str) -> Option<(String, String)> {
    let payload: Value = serde_json::from_str(payload_text).ok()?;
    let function_name = match header_name {
        "" => payload.get("name")?.as_str()?.to_owned(),
        named_header => named_header.to_owned(),
    };
    if function_name.is_empty() {
        return None;
    }
    let arguments_json = match payload.get("args") {
        // A call with no arguments named is a call with none.
        None | Some(Value::Null) => "{}".to_owned(),
        Some(arguments_value @ Value::Object(_)) => serde_json::to_string(arguments_value).ok()?,
        Some(_) => return None,
    };
    Some((function_name, arguments_json))
}

/// Decodes the tokens held for one message's name or document. A character
/// cut off there stays cut off, so it is decoded as it stands.
fn decode_held_tokens(
    chat_format: &Inkling2ChatFormat,
    held_token_ids: &[u32],
) -> Result<String, Inkling2ChatFormatError> {
    if held_token_ids.is_empty() {
        return Ok(String::new());
    }
    chat_format.decode(held_token_ids)
}

#[cfg(test)]
#[path = "reply_reader_tests.rs"]
mod reply_reader_tests;
