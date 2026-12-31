//! Re-exports the pure-Rust Qwen4 `TiktokenBpe` implementation from
//! `chat-protocol` so `qwen-format` stays free of `qwen4-ngram-store`.

pub(crate) use chat_protocol::tiktoken_bpe::TiktokenBpe;
#[cfg(test)]
pub(crate) use chat_protocol::tiktoken_bpe::TiktokenBpeError;

#[cfg(test)]
#[path = "tiktoken_bpe_tests.rs"]
mod tiktoken_bpe_tests;
