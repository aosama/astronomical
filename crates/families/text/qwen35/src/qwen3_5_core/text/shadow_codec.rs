//! Adapter connecting `TokenizerBackend` to `engine-core`'s lazy JSON-escaped
//! and unified-diff shadow suffix automata plus contiguous digit discovery.

use std::borrow::Cow;
use std::sync::Arc;

use engine_core::speculative_decoding::shadow_automaton::ShadowTokenCodec;

use super::tokenizer_backend::TokenizerBackend;

/// Tokenizer-backed shadow codec and contiguous ASCII digit token base (`'0'`)
/// shared across all requests served by one loaded model.
#[derive(Clone)]
pub struct SuffixShadowResources {
    pub codec: Arc<dyn ShadowTokenCodec>,
    pub digit_zero_token_id: Option<u32>,
}

impl std::fmt::Debug for SuffixShadowResources {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SuffixShadowResources")
            .field("digit_zero_token_id", &self.digit_zero_token_id)
            .finish_non_exhaustive()
    }
}

struct TokenizerShadowCodec {
    tokenizer: TokenizerBackend,
}

impl ShadowTokenCodec for TokenizerShadowCodec {
    fn token_piece_bytes(&self, token_id: u32) -> Option<Cow<'_, [u8]>> {
        self.tokenizer
            .id_to_token(token_id)
            .map(|piece| Cow::Owned(piece.into_bytes()))
    }

    fn decode_tokens(&self, token_ids: &[u32]) -> Option<String> {
        self.tokenizer.decode(token_ids, false).ok()
    }

    fn encode_text(&self, text: &str) -> Option<Vec<u32>> {
        self.tokenizer.encode(text, false).ok()
    }
}

/// Builds `SuffixShadowResources` from `tokenizer`, discovering `digit_zero_token_id`
/// only when `'0'..='9'` occupy ten strictly contiguous token IDs.
#[must_use]
pub fn suffix_shadow_resources_from_tokenizer(
    tokenizer: TokenizerBackend,
) -> SuffixShadowResources {
    let digit_zero_token_id = discover_contiguous_digit_zero_token_id(&tokenizer);
    SuffixShadowResources {
        codec: Arc::new(TokenizerShadowCodec { tokenizer }),
        digit_zero_token_id,
    }
}

/// Returns the token ID of `"0"` iff `"0"` through `"9"` are mapped to
/// contiguous IDs `d0..d0+10`.
#[must_use]
pub fn discover_contiguous_digit_zero_token_id(tokenizer: &TokenizerBackend) -> Option<u32> {
    let digit_zero_id = tokenizer.token_to_id("0")?;
    for offset in 1..10u32 {
        let digit_char = (b'0' + offset as u8) as char;
        let digit_str = digit_char.to_string();
        if tokenizer.token_to_id(&digit_str) != Some(digit_zero_id + offset) {
            return None;
        }
    }
    Some(digit_zero_id)
}

#[cfg(test)]
mod shadow_codec_tests {
    use super::discover_contiguous_digit_zero_token_id;
    use crate::qwen3_5_core::text::tokenizer_backend::TokenizerBackend;

    fn tokenizer_from_vocab_entries(entries: &[(&str, u32)]) -> TokenizerBackend {
        let mut vocab_pairs = Vec::with_capacity(entries.len());
        for &(token, id) in entries {
            vocab_pairs.push(format!("\"{token}\": {id}"));
        }
        let json = format!(
            r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}}}}"#,
            vocab_pairs.join(",")
        );
        TokenizerBackend::from_huggingface_bytes(json.as_bytes()).expect("valid test tokenizer")
    }

    #[test]
    fn should_discover_contiguous_ascii_digit_base_and_reject_gaps_or_missing_zero() {
        let contiguous = tokenizer_from_vocab_entries(&[
            ("0", 15),
            ("1", 16),
            ("2", 17),
            ("3", 18),
            ("4", 19),
            ("5", 20),
            ("6", 21),
            ("7", 22),
            ("8", 23),
            ("9", 24),
        ]);
        assert_eq!(
            discover_contiguous_digit_zero_token_id(&contiguous),
            Some(15)
        );

        let gapped = tokenizer_from_vocab_entries(&[
            ("0", 15),
            ("1", 16),
            ("2", 17),
            ("3", 18),
            ("4", 19),
            ("5", 20),
            ("6", 21),
            ("7", 22),
            ("8", 23),
            ("9", 99),
        ]);
        assert_eq!(discover_contiguous_digit_zero_token_id(&gapped), None);

        let missing_zero = tokenizer_from_vocab_entries(&[("1", 16), ("2", 17)]);
        assert_eq!(discover_contiguous_digit_zero_token_id(&missing_zero), None);
    }
}
