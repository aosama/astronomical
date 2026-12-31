//! Re-exports the pure-Rust [`TiktokenBpe`] implementation from `chat-protocol`
//! with `Qwen4NgramStoreError`-typed file-loading and encoding adapters.

use std::fs;
use std::path::Path;

pub use chat_protocol::tiktoken_bpe::{TiktokenBpe, TiktokenBpeError};

use crate::error::Qwen4NgramStoreError;

/// Loads `tiktoken.model` and `tokenizer_config.json` from `model_directory`.
pub fn load_tiktoken_bpe_from_model_directory(
    model_directory: &Path,
    minimum_vocabulary_size: u32,
) -> Result<TiktokenBpe, Qwen4NgramStoreError> {
    let model_path = model_directory.join("tiktoken.model");
    let config_path = model_directory.join("tokenizer_config.json");
    let tiktoken_bytes = fs::read(&model_path).map_err(|source| Qwen4NgramStoreError::FileIo {
        file_path: model_path,
        source,
    })?;
    let config_bytes = fs::read(&config_path).map_err(|source| Qwen4NgramStoreError::FileIo {
        file_path: config_path,
        source,
    })?;
    TiktokenBpe::from_bytes(&tiktoken_bytes, &config_bytes, minimum_vocabulary_size).map_err(
        |err| Qwen4NgramStoreError::Tokenizer {
            reason: err.to_string(),
        },
    )
}

/// Convenience adapter mapping [`TiktokenBpeError`] into [`Qwen4NgramStoreError`].
pub fn encode_tiktoken_checked(
    tokenizer: &TiktokenBpe,
    text: &str,
    allow_special: bool,
) -> Result<Vec<u32>, Qwen4NgramStoreError> {
    tokenizer
        .encode(text, allow_special)
        .map_err(|err| Qwen4NgramStoreError::Tokenizer {
            reason: err.to_string(),
        })
}
