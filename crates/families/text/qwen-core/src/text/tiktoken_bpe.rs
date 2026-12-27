//! Re-exports the shared pure-Rust Qwen4 `TiktokenBpe` implementation from
//! `qwen4-ngram-store` so both the Qwen4 inference stack and the Layer-1 PLE
//! N-gram database execute identical BPE tokenization.

pub(crate) use qwen4_ngram_store::tokenizer::TiktokenBpe;
#[cfg(test)]
pub(crate) use qwen4_ngram_store::tokenizer::TiktokenBpeError;

#[cfg(test)]
#[path = "tiktoken_bpe_tests.rs"]
mod tiktoken_bpe_tests;
