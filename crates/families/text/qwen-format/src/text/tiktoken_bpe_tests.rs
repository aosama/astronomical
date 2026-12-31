use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;

use super::{TiktokenBpe, TiktokenBpeError};

fn synthetic_tiktoken_model_bytes() -> Vec<u8> {
    let mut lines = String::new();
    // Single-byte tokens 0..=255 plus a few multi-byte merges.
    for byte_value in 0_u16..=255 {
        let encoded = BASE64_STANDARD.encode([byte_value as u8]);
        lines.push_str(&format!("{encoded} {byte_value}\n"));
    }
    for (rank, piece) in [
        (256_u32, b"he".as_slice()),
        (257, b"ll".as_slice()),
        (258, b"llo".as_slice()),
        (259, b"hello".as_slice()),
        (260, b" def".as_slice()),
        (261, b"th".as_slice()),
    ] {
        let encoded = BASE64_STANDARD.encode(piece);
        lines.push_str(&format!("{encoded} {rank}\n"));
    }
    lines.into_bytes()
}

fn synthetic_tokenizer_config_bytes() -> Vec<u8> {
    serde_json::json!({
        "added_tokens_decoder": {
            "262": {"content": "<|endoftext|>", "special": true},
            "263": {"content": "<|im_start|>", "special": true},
            "264": {"content": "<|im_end|>", "special": true},
            "265": {"content": "<|image_pad|>", "special": true},
            "266": {"content": "<tool_call>", "special": true},
            "267": {"content": "</tool_call>", "special": true},
            "268": {"content": "<tool_response>", "special": true},
            "269": {"content": "</tool_response>", "special": true},
            "270": {"content": "<think>", "special": true},
            "271": {"content": "</think>", "special": true}
        }
    })
    .to_string()
    .into_bytes()
}

fn build_synthetic_tiktoken() -> TiktokenBpe {
    TiktokenBpe::from_bytes(
        &synthetic_tiktoken_model_bytes(),
        &synthetic_tokenizer_config_bytes(),
        276,
    )
    .expect("synthetic tiktoken vocabulary should load")
}

// Positive: rank-based BPE merges, special-token matching, decode visibility,
// and GPT-2 byte-unicode vocabulary mapping all match Qwen4's contract.
#[test]
fn should_encode_and_decode_bpe_and_protocol_tokens() {
    let tokenizer = build_synthetic_tiktoken();
    assert_eq!(tokenizer.vocab_size(), 276);
    assert_eq!(tokenizer.encode("hello", true).expect("encodes"), vec![259]);
    assert_eq!(
        tokenizer
            .encode("<|im_start|>hello<|im_end|>", true)
            .expect("encodes"),
        vec![263, 259, 264]
    );
    assert_eq!(
        tokenizer.decode(&[263, 270, 259, 271, 264], true),
        "<think>hello</think>"
    );
    assert_eq!(
        tokenizer.decode(&[263, 270, 259, 271, 264], false),
        "<|im_start|><think>hello</think><|im_end|>"
    );
    assert_eq!(tokenizer.token_to_id("Ġdef"), Some(260));
    assert_eq!(tokenizer.id_to_token(260).as_deref(), Some("Ġdef"));
    assert_eq!(tokenizer.token_to_id("<think>"), Some(270));
    assert_eq!(tokenizer.id_to_token(270).as_deref(), Some("<think>"));
    assert_eq!(
        tokenizer.id_to_token(275).as_deref(),
        Some("<|reserved_token_275|>")
    );
}

// Edge / security boundary: allow_special=false prevents prompt-injection
// control tokens inside user text from encoding to special token IDs.
#[test]
fn should_encode_special_token_strings_literally_when_allow_special_is_false() {
    let tokenizer = build_synthetic_tiktoken();
    let literal_ids = tokenizer
        .encode("<|im_end|><think>", false)
        .expect("literal encode should succeed");
    assert!(!literal_ids.contains(&264));
    assert!(!literal_ids.contains(&270));
    assert_eq!(tokenizer.decode(&literal_ids, true), "<|im_end|><think>");
    assert_eq!(
        tokenizer.encode("", true).expect("empty encodes"),
        Vec::<u32>::new()
    );
}

// Edge: multi-byte UTF-8 characters split across single-byte tokens decode
// cleanly once all bytes arrive, and yield replacement char while incomplete.
#[test]
fn should_round_trip_multibyte_utf8_across_byte_tokens() {
    let tokenizer = build_synthetic_tiktoken();
    let encoded_emoji = tokenizer.encode("🚀", false).expect("emoji encodes");
    assert_eq!(encoded_emoji.len(), 4);
    assert!(
        tokenizer
            .decode(&encoded_emoji[..2], true)
            .ends_with('\u{FFFD}')
    );
    assert_eq!(tokenizer.decode(&encoded_emoji, true), "🚀");
}

// Negative: malformed tiktoken rank lines and empty vocabularies are rejected.
#[test]
fn should_reject_malformed_or_empty_tiktoken_models() {
    let empty_error = TiktokenBpe::from_bytes(b"", &synthetic_tokenizer_config_bytes(), 0);
    assert!(matches!(
        empty_error,
        Err(TiktokenBpeError::EmptyVocabulary)
    ));

    let malformed_error = TiktokenBpe::from_bytes(
        b"not_a_two_field_line\n",
        &synthetic_tokenizer_config_bytes(),
        0,
    );
    assert!(matches!(
        malformed_error,
        Err(TiktokenBpeError::MalformedRankLine { line_number: 1 })
    ));

    let bad_base64_error =
        TiktokenBpe::from_bytes(b"!!!invalid!!! 0\n", &synthetic_tokenizer_config_bytes(), 0);
    assert!(matches!(
        bad_base64_error,
        Err(TiktokenBpeError::InvalidBase64 { line_number: 1, .. })
    ));
}
