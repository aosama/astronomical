//! Shared unit-test fixtures for `chat-protocol`.

use std::str::FromStr;

use ipc_protocol::ChatToolDefinition;
use serde_json::json;
use tokenizers::{
    AddedToken, Tokenizer,
    decoders::byte_level::ByteLevel as ByteLevelDecoder,
    models::bpe::{BPE, Vocab},
    pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer,
};

use crate::tool_calls::DeclaredToolSchemas;

/// Builds a minimal ByteLevel BPE tokenizer whose vocabulary contains every
/// single-byte token plus `<think>` and `</think>` special tokens so tests can
/// feed arbitrary multi-byte UTF-8 sequences split across token boundaries.
pub(crate) fn single_byte_level_tokenizer() -> Tokenizer {
    let mut vocab = Vocab::default();
    let mut sorted_chars: Vec<char> = ByteLevelPreTokenizer::alphabet().into_iter().collect();
    sorted_chars.sort_unstable();
    for (token_index, symbol) in sorted_chars.into_iter().enumerate() {
        vocab.insert(symbol.to_string(), token_index as u32);
    }
    let bpe_model = BPE::builder()
        .vocab_and_merges(vocab, Vec::new())
        .build()
        .expect("single-byte BPE vocabulary should construct");
    let mut tokenizer = Tokenizer::new(bpe_model);
    tokenizer.with_pre_tokenizer(Some(ByteLevelPreTokenizer::new(false, true, false)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    tokenizer
        .add_special_tokens([
            AddedToken::from("<think>", true),
            AddedToken::from("</think>", true),
        ])
        .expect("special tokens should register");
    tokenizer
}

/// Builds a tiny whitespace-split WordLevel tokenizer from an explicit ordered
/// token list where index 0 is `"<unk>"`.
pub(crate) fn word_level_tokenizer(tokens: &[&str]) -> Tokenizer {
    let vocab_entries: serde_json::Map<String, serde_json::Value> = tokens
        .iter()
        .enumerate()
        .map(|(index, token)| ((*token).to_owned(), json!(index)))
        .collect();
    let tokenizer_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab_entries,
            "unk_token": "<unk>"
        }
    });
    Tokenizer::from_str(&tokenizer_json.to_string()).unwrap()
}

pub(crate) fn declared_image_tool() -> DeclaredToolSchemas {
    DeclaredToolSchemas::from_definitions(&[ChatToolDefinition {
        name: "generate_image".to_owned(),
        description: Some("Create an image".to_owned()),
        parameters_json: json!({
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "seed": {"type": "integer"}
            }
        })
        .to_string(),
    }])
    .unwrap()
}
