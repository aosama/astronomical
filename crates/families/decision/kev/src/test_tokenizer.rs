//! A word-level tokenizer with Kev's five control tokens, for unit tests of
//! the row layout.

use crate::qwen_tokenizer::word_level_fixture_tokenizer_bytes;

pub(super) const UNKNOWN_TOKEN_ID: u32 = 0;
pub(super) const STATE_TOKEN_ID: u32 = 1;
pub(super) const QUESTION_TOKEN_ID: u32 = 2;
pub(super) const OPTION_OPENING_TOKEN_ID: u32 = 3;
pub(super) const OPTION_CLOSING_TOKEN_ID: u32 = 4;
pub(super) const DECISION_TOKEN_ID: u32 = 5;
pub(super) const FIRST_WORD_TOKEN_ID: u32 = 10;
pub(super) const WORDS: [&str; 6] = ["to", "be", "or", "not", "no", "yes"];
pub(super) const KEV_CONTROL_TOKEN_NAMES: [&str; 5] = [
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|fim_suffix|>",
];

/// The tokenizer's JSON, with `control_token_names` in Kev's order.
pub(super) fn tokenizer_bytes_with(control_token_names: [&str; 5]) -> Vec<u8> {
    word_level_fixture_tokenizer_bytes(&control_token_names, &WORDS, FIRST_WORD_TOKEN_ID)
}

/// The token of one of `WORDS`.
pub(super) fn word_token_id(word: &str) -> u32 {
    let word_index = WORDS
        .iter()
        .position(|known_word| *known_word == word)
        .expect("the word is in the fixture vocabulary");
    FIRST_WORD_TOKEN_ID + word_index as u32
}
