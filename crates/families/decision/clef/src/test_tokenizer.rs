//! A word-level tokenizer with Qwen's chat markers, for unit tests of Clef's
//! prompt layout.

use crate::qwen_tokenizer::word_level_fixture_tokenizer_bytes;

pub(super) const CHAT_MARKERS: [&str; 2] = ["<|im_start|>", "<|im_end|>"];
pub(super) const FIRST_WORD_TOKEN_ID: u32 = 10;
pub(super) const WORDS: [&str; 4] = ["to", "be", "or", "not"];

/// The tokenizer's JSON, with `chat_markers` as its special tokens.
pub(super) fn tokenizer_bytes_with(chat_markers: [&str; 2]) -> Vec<u8> {
    word_level_fixture_tokenizer_bytes(&chat_markers, &WORDS, FIRST_WORD_TOKEN_ID)
}
