//! How a conversation becomes prompt tokens and how reply tokens become
//! text and reasoning.
//!
//! The prompt format is the pack's own: its chat template is rendered at
//! run time, so a pack with another template needs no code change. What is
//! written here is what the template cannot do: keep text a person typed
//! from forming control tokens, refuse what the engine does not serve yet,
//! and read the messages the model opens itself.

mod chat_format;
mod content_neutralising;
mod conversation;
mod picture_prompt;
mod processor;
mod reply_reader;

pub use chat_format::Inkling2ChatFormatError;
pub use processor::{Inkling2GenerationProcessor, Inkling2RequestLimits};
pub use reply_reader::Inkling2ReplyReader;

#[cfg(test)]
pub(crate) mod chat_test_support;
