//! Bounded Qwen3.5 `tokenizer.json` loading and required special-token lookup
//! shared by the Kev and Clef decision families (issue #3377).
//!
//! Both families load a standard Qwen3.5 `tokenizer.json` with the same
//! 64 * 1024 * 1024-byte safety ceiling, refuse tokenizers missing their
//! required markers or control tokens before any model weights run, and encode
//! segments without adding implicit beginning/end tokens.

use std::path::Path;

use decision_contract::DecisionFailure;
use tokenizers::Tokenizer;

/// A Qwen3.5 `tokenizer.json` is roughly 20 * 1024 * 1024 bytes; three times
/// that leaves headroom for extended vocabularies while bounding file reads.
pub const MAXIMUM_QWEN_TOKENIZER_BYTES: u64 = 64 * 1024 * 1024;

pub struct BoundedQwenTokenizer {
    tokenizer: Tokenizer,
    family_name: &'static str,
}

impl BoundedQwenTokenizer {
    pub fn read_with_required_tokens<const TOKEN_COUNT: usize>(
        model_directory: &Path,
        family_name: &'static str,
        required_special_tokens: [&str; TOKEN_COUNT],
    ) -> Result<(Self, [u32; TOKEN_COUNT]), DecisionFailure> {
        Self::read_with_required_tokens_and_byte_limit(
            model_directory,
            family_name,
            required_special_tokens,
            MAXIMUM_QWEN_TOKENIZER_BYTES,
        )
    }

    pub(crate) fn read_with_required_tokens_and_byte_limit<const TOKEN_COUNT: usize>(
        model_directory: &Path,
        family_name: &'static str,
        required_special_tokens: [&str; TOKEN_COUNT],
        maximum_tokenizer_bytes: u64,
    ) -> Result<(Self, [u32; TOKEN_COUNT]), DecisionFailure> {
        let tokenizer_path = model_directory.join("tokenizer.json");
        let tokenizer_size_bytes = std::fs::metadata(&tokenizer_path)
            .map_err(|_| unusable_tokenizer(family_name, "tokenizer.json is missing"))?
            .len();
        if tokenizer_size_bytes > maximum_tokenizer_bytes {
            return Err(unusable_tokenizer(
                family_name,
                "tokenizer.json is too large",
            ));
        }
        let tokenizer_bytes = std::fs::read(&tokenizer_path)
            .map_err(|_| unusable_tokenizer(family_name, "tokenizer.json cannot be read"))?;
        Self::from_json_bytes_with_required_tokens(
            &tokenizer_bytes,
            family_name,
            required_special_tokens,
        )
    }

    pub fn from_json_bytes_with_required_tokens<const TOKEN_COUNT: usize>(
        tokenizer_bytes: &[u8],
        family_name: &'static str,
        required_special_tokens: [&str; TOKEN_COUNT],
    ) -> Result<(Self, [u32; TOKEN_COUNT]), DecisionFailure> {
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes).map_err(|load_error| {
            unusable_tokenizer(family_name, &format!("it failed to load: {load_error}"))
        })?;
        let mut resolved_token_ids = [0_u32; TOKEN_COUNT];
        for (resolved_slot, special_token_text) in
            resolved_token_ids.iter_mut().zip(required_special_tokens)
        {
            *resolved_slot = tokenizer.token_to_id(special_token_text).ok_or_else(|| {
                unusable_tokenizer(
                    family_name,
                    &format!("it has no {special_token_text} token"),
                )
            })?;
        }
        Ok((
            Self {
                tokenizer,
                family_name,
            },
            resolved_token_ids,
        ))
    }

    /// Encodes `text` without implicit beginning or end tokens (`add_special_tokens = false`).
    pub fn encode_without_special_tokens(&self, text: &str) -> Result<Vec<u32>, DecisionFailure> {
        let encoding = self.tokenizer.encode(text, false).map_err(|encode_error| {
            DecisionFailure::fatal_execution(&format!(
                "{}'s tokenizer failed: {encode_error}",
                self.family_name
            ))
        })?;
        Ok(encoding.get_ids().to_vec())
    }
}

fn unusable_tokenizer(family_name: &str, reason: &str) -> DecisionFailure {
    DecisionFailure::fatal_execution(&format!(
        "{family_name}'s tokenizer cannot be used: {reason}"
    ))
}

/// Builds a small deterministic `WordLevel` `tokenizer.json` payload with
/// `<unk>` at id `0`, `special_tokens` starting at id `1`, and `vocabulary_words`
/// starting at `first_word_token_id`, used by Kev and Clef prompt/row tests.
#[doc(hidden)]
pub fn word_level_fixture_tokenizer_bytes(
    special_tokens: &[&str],
    vocabulary_words: &[&str],
    first_word_token_id: u32,
) -> Vec<u8> {
    let unknown_token_id = 0_u32;
    let mut vocabulary = serde_json::Map::new();
    vocabulary.insert("<unk>".to_owned(), serde_json::json!(unknown_token_id));
    let mut added_tokens = vec![added_special_token_entry(unknown_token_id, "<unk>")];
    for (special_index, special_token) in special_tokens.iter().enumerate() {
        let token_id = 1 + special_index as u32;
        vocabulary.insert((*special_token).to_owned(), serde_json::json!(token_id));
        added_tokens.push(added_special_token_entry(token_id, special_token));
    }
    for (word_index, word) in vocabulary_words.iter().enumerate() {
        vocabulary.insert(
            (*word).to_owned(),
            serde_json::json!(first_word_token_id + word_index as u32),
        );
    }
    serde_json::to_vec(&serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocabulary, "unk_token": "<unk>" },
    }))
    .expect("the fixture tokenizer serializes")
}

fn added_special_token_entry(token_id: u32, token_content: &str) -> serde_json::Value {
    serde_json::json!({
        "id": token_id,
        "content": token_content,
        "single_word": false,
        "lstrip": false,
        "rstrip": false,
        "normalized": false,
        "special": true,
    })
}

#[cfg(test)]
#[path = "qwen_tokenizer_tests.rs"]
mod tests;
