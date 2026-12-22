use super::{IncrementalUtf8TokenStream, safe_decoded_suffix};
use crate::test_support::single_byte_level_tokenizer;

#[test]
fn should_decode_split_multibyte_utf8_and_flush_truncated_sequences() {
    let tokenizer = single_byte_level_tokenizer();
    let encoded_tokens = tokenizer
        .encode("思考🚀", false)
        .expect("multibyte text should encode")
        .get_ids()
        .to_vec();
    let mut stream = IncrementalUtf8TokenStream::default();
    let mut assembled_text = String::new();
    for &token_id in &encoded_tokens {
        if let Some(chunk) = stream
            .push_token(token_id, |ids| tokenizer.decode(ids, false))
            .expect("decode should succeed")
        {
            assembled_text.push_str(&chunk);
        }
    }
    assert!(
        stream
            .finish(|ids| tokenizer.decode(ids, false))
            .expect("finish should succeed")
            .is_none()
    );
    assert_eq!(assembled_text, "思考🚀");

    // Boundary: truncated 4-byte emoji flushes as replacement character on finish.
    let emoji_tokens = tokenizer
        .encode("🚀", false)
        .expect("emoji should encode")
        .get_ids()
        .to_vec();
    assert_eq!(emoji_tokens.len(), 4);
    let mut truncated_stream = IncrementalUtf8TokenStream::default();
    assert!(
        truncated_stream
            .push_token(emoji_tokens[0], |ids| tokenizer.decode(ids, false))
            .unwrap()
            .is_none()
    );
    assert!(
        truncated_stream
            .push_token(emoji_tokens[1], |ids| tokenizer.decode(ids, false))
            .unwrap()
            .is_none()
    );
    assert!(truncated_stream.has_pending_tokens());
    let flushed = truncated_stream
        .finish(|ids| tokenizer.decode(ids, false))
        .unwrap();
    assert_eq!(flushed.as_deref(), Some("\u{FFFD}"));
    assert!(!truncated_stream.has_pending_tokens());
}

#[test]
fn should_propagate_decoder_errors_and_preserve_char_boundaries_on_prefix_rewrite() {
    // Negative: decoder failure surfaces to the caller.
    let mut failing_stream = IncrementalUtf8TokenStream::default();
    let decode_failure =
        failing_stream.push_token::<&'static str>(7, |_| Err("corrupt token table"));
    assert_eq!(decode_failure, Err("corrupt token table"));

    // Positive: monotonic extension.
    assert_eq!(safe_decoded_suffix("hello ", "hello world"), "world");

    // Edge: replacement char rewritten into a 4-byte emoji (byte len 6 would land mid-emoji).
    assert_eq!(safe_decoded_suffix("hi \u{FFFD}", "hi 🚀!"), "🚀!");

    // Negative/boundary: full decoded string shorter than previously emitted text.
    assert_eq!(safe_decoded_suffix("🚀abcdef", "🚀"), "");
    assert_eq!(safe_decoded_suffix("🚀abcdef", "a"), "a");
}
