//! Qwen4 `tiktoken.model` BPE tokenizer and zero-hint chat wire prompt encoder.

pub mod prompt_encoder;
pub mod tiktoken_bpe;

pub use prompt_encoder::{Qwen4ChatMessage, Qwen4ChatRole, Qwen4PromptEncoder};
pub use tiktoken_bpe::{
    TiktokenBpe, TiktokenBpeError, encode_tiktoken_checked, load_tiktoken_bpe_from_model_directory,
};
