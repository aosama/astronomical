//! Inkling 2's chat format: how a conversation becomes prompt tokens and how
//! reply tokens become text and reasoning.
//!
//! A prompt is a run of messages. Each opens with a role token, names its
//! kind with a content token and closes with an end token. Nothing invites
//! the reply: the model opens its own messages, first reasoning and then
//! text, and ends with the end-of-sampling token.

mod chat_tokenizer;
mod control_tokens;
mod processor;
mod prompt;
mod reply_translator;

pub use chat_tokenizer::{InklingChatTokenizer, InklingChatTokenizerError};
pub use processor::{Inkling2GenerationProcessor, InklingRequestLimits};
pub use reply_translator::InklingRequestOutput;

#[cfg(test)]
mod chat_test_support;
#[cfg(test)]
pub(crate) use chat_test_support::BYTE_LEVEL_TOKENIZER_JSON as BYTE_LEVEL_TOKENIZER_FIXTURE;
#[cfg(test)]
mod processor_tests;
#[cfg(test)]
mod prompt_tests;
#[cfg(test)]
mod reply_translator_tests;
