use ipc_protocol::ChatGenerationOutput;
use tokenizers::{
    AddedToken, Tokenizer,
    decoders::byte_level::ByteLevel as ByteLevelDecoder,
    models::bpe::{BPE, Vocab},
    pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer,
};

use super::{BonsaiAneReplyReader, safe_decoded_suffix};
use crate::tool_calls::DeclaredToolSchemas;

/// Builds a minimal ByteLevel BPE tokenizer whose vocabulary contains every
/// single-byte token plus `<think>` and `</think>` special tokens so tests can
/// feed arbitrary multi-byte UTF-8 sequences split across token boundaries.
fn single_byte_level_tokenizer() -> Tokenizer {
    let mut vocab = Vocab::default();
    let byte_to_char = ByteLevelPreTokenizer::alphabet();
    // Build deterministic IDs for every byte-level printable symbol.
    let mut sorted_chars: Vec<char> = byte_to_char.into_iter().collect();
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

pub(crate) fn collect_outputs(outputs: Vec<ChatGenerationOutput>) -> (String, String) {
    let mut reasoning = String::new();
    let mut visible = String::new();
    for output in outputs {
        match output {
            ChatGenerationOutput::Reasoning { text } => reasoning.push_str(&text),
            ChatGenerationOutput::Text { text } => visible.push_str(&text),
            ChatGenerationOutput::ToolCall { .. } => panic!("unexpected tool call"),
        }
    }
    (reasoning, visible)
}

#[test]
fn should_stream_split_multibyte_utf8_emoji_and_cjk_with_special_tokens() {
    let tokenizer = single_byte_level_tokenizer();
    let encoding = tokenizer
        .encode("<think>思考🚀</think>Hello 🌍 世界!", false)
        .expect("multibyte prompt should encode");
    assert!(
        encoding.get_ids().len() > 15,
        "multibyte characters should split across individual byte-level tokens"
    );

    let mut reader = BonsaiAneReplyReader::new(false, DeclaredToolSchemas::default());
    let mut all_outputs = Vec::new();
    for &token_id in encoding.get_ids() {
        let emitted = reader
            .push_token(&tokenizer, token_id)
            .expect("push_token should decode split UTF-8 cleanly");
        all_outputs.extend(emitted);
    }
    all_outputs.extend(
        reader
            .finish_with_tokenizer(&tokenizer)
            .expect("finish_with_tokenizer should flush remaining tags"),
    );

    let (reasoning, visible) = collect_outputs(all_outputs);
    assert_eq!(reasoning, "思考🚀");
    assert_eq!(visible, "Hello 🌍 世界!");
}

#[test]
fn should_flush_truncated_multibyte_utf8_on_finish_without_panicking() {
    let tokenizer = single_byte_level_tokenizer();
    let emoji_tokens = tokenizer
        .encode("🚀", false)
        .expect("emoji should encode")
        .get_ids()
        .to_vec();
    assert_eq!(emoji_tokens.len(), 4);

    // Feed only the first two bytes of a 4-byte emoji, then terminate.
    let mut reader = BonsaiAneReplyReader::new(false, DeclaredToolSchemas::default());
    assert!(
        reader
            .push_token(&tokenizer, emoji_tokens[0])
            .expect("first byte should buffer")
            .is_empty()
    );
    assert!(
        reader
            .push_token(&tokenizer, emoji_tokens[1])
            .expect("second byte should buffer")
            .is_empty()
    );

    let flushed = reader
        .finish_with_tokenizer(&tokenizer)
        .expect("finish_with_tokenizer must flush pending incomplete bytes");
    let (_, visible) = collect_outputs(flushed);
    assert_eq!(visible, "\u{FFFD}");
}

#[test]
fn should_recover_after_exceeding_pending_utf8_window_without_slicing_mid_char() {
    let tokenizer = single_byte_level_tokenizer();
    let emoji_tokens = tokenizer
        .encode("🚀", false)
        .expect("emoji should encode")
        .get_ids()
        .to_vec();
    let ok_tokens = tokenizer
        .encode("ok", false)
        .expect("ascii should encode")
        .get_ids()
        .to_vec();

    // Feed 5 leading invalid UTF-8 bytes so MAX_PENDING_UTF8_TOKENS triggers
    // full-decode fallback, then append valid ASCII.
    let mut reader = BonsaiAneReplyReader::new(false, DeclaredToolSchemas::default());
    let mut all_outputs = Vec::new();
    for _ in 0..5 {
        all_outputs.extend(
            reader
                .push_token(&tokenizer, emoji_tokens[0])
                .expect("invalid byte stream should not panic or fail"),
        );
    }
    for &token_id in &ok_tokens {
        all_outputs.extend(
            reader
                .push_token(&tokenizer, token_id)
                .expect("valid suffix after invalid bytes should stream cleanly"),
        );
    }
    all_outputs.extend(
        reader
            .finish_with_tokenizer(&tokenizer)
            .expect("finish should succeed"),
    );
    let (_, visible) = collect_outputs(all_outputs);
    assert!(visible.ends_with("ok"));
}

#[test]
fn should_compute_utf8_safe_suffix_even_when_emitted_prefix_diverges_or_shrinks() {
    // Positive: normal monotonic extension.
    assert_eq!(safe_decoded_suffix("hello ", "hello world"), "world");

    // Edge: replacement char rewritten into a 4-byte emoji (emitted byte len 6
    // would land inside the 4-byte emoji if sliced naively by byte offset).
    assert_eq!(safe_decoded_suffix("hi \u{FFFD}", "hi 🚀!"), "🚀!");

    // Negative/boundary: full decoded string shorter than previously emitted text.
    assert_eq!(safe_decoded_suffix("🚀abcdef", "🚀"), "");
    assert_eq!(safe_decoded_suffix("🚀abcdef", "a"), "a");
}
