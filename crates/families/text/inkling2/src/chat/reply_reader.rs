//! Turns the model's reply tokens into text and reasoning.
//!
//! The model writes its own message headers. A reply is one or more
//! messages, each a role token, an optional name, a content token, the
//! content and an end token. Reasoning and text are passed on as they are
//! written; every other kind of message is dropped until the engine serves it.

use ipc_protocol::ChatGenerationOutput;

use super::chat_format::{Inkling2ChatFormat, Inkling2ChatFormatError};

/// What the tokens being read belong to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReplyChannel {
    /// No message is open.
    BetweenMessages,
    /// A message has opened and has not yet named its content.
    Header,
    Reasoning,
    Text,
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
}

impl Default for Inkling2ReplyReader {
    fn default() -> Self {
        Self {
            channel: ReplyChannel::BetweenMessages,
            undecoded_token_ids: Vec::new(),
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
            let closed_content = self.take_undecoded_content(chat_format)?;
            self.channel = self.channel_after_control_token(chat_format, generated_token_id);
            return Ok(closed_content);
        }
        match self.channel {
            // A name between the role token and the content token.
            ReplyChannel::Header | ReplyChannel::Dropped => Ok(Vec::new()),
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
        self.take_undecoded_content(chat_format)
    }

    fn channel_after_control_token(
        &self,
        chat_format: &Inkling2ChatFormat,
        control_token_id: u32,
    ) -> ReplyChannel {
        let control_token_ids = chat_format.control_token_ids();
        if control_token_id == control_token_ids.model_message {
            return ReplyChannel::Header;
        }
        if control_token_id == control_token_ids.end_of_message {
            return ReplyChannel::BetweenMessages;
        }
        if self.channel != ReplyChannel::Header {
            // A stray control token inside content changes nothing.
            return self.channel;
        }
        if control_token_id == control_token_ids.thinking_content {
            ReplyChannel::Reasoning
        } else if control_token_id == control_token_ids.text_content {
            ReplyChannel::Text
        } else {
            ReplyChannel::Dropped
        }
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
            ReplyChannel::BetweenMessages | ReplyChannel::Header | ReplyChannel::Dropped => {
                Vec::new()
            }
        }
    }
}

#[cfg(test)]
#[path = "reply_reader_tests.rs"]
mod reply_reader_tests;
