use super::{IncrementalUtf8TokenStream, StrictUtf8StreamError, safe_decoded_suffix};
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
        if let Some(decoded_text_segment) = stream
            .push_token(token_id, |token_ids| tokenizer.decode(token_ids, false))
            .expect("decode should succeed")
        {
            assembled_text.push_str(&decoded_text_segment);
        }
    }
    assert!(
        stream
            .finish(|token_ids| tokenizer.decode(token_ids, false))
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
            .push_token(emoji_tokens[0], |token_ids| {
                tokenizer.decode(token_ids, false)
            })
            .unwrap()
            .is_none()
    );
    assert!(
        truncated_stream
            .push_token(emoji_tokens[1], |token_ids| {
                tokenizer.decode(token_ids, false)
            })
            .unwrap()
            .is_none()
    );
    assert!(truncated_stream.has_pending_tokens());
    let flushed = truncated_stream
        .finish(|token_ids| tokenizer.decode(token_ids, false))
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

#[test]
fn should_enforce_monotonic_prefix_on_strict_stream_flush() {
    let mut strict_stream = IncrementalUtf8TokenStream::default();
    // Edge: empty finish with no pending tokens returns Ok(None) without invoking decoder.
    assert_eq!(
        strict_stream.finish_strict::<&str>(|_| Err("must not be called")),
        Ok(None)
    );
    // Edge: empty decoded token returns Ok(None) and leaves no pending tokens.
    assert_eq!(
        strict_stream.push_token_strict::<&str>(0, |_| Ok(String::new())),
        Ok(None)
    );
    assert!(!strict_stream.has_pending_tokens());

    assert_eq!(
        strict_stream.push_token_strict::<&str>(1, |_| Ok("alpha ".to_owned())),
        Ok(Some("alpha ".to_owned()))
    );
    assert_eq!(
        strict_stream.push_token_strict::<&str>(2, |_| Ok("\u{FFFD}".to_owned())),
        Ok(None)
    );
    // Negative: decoder rewrites previously emitted prefix on finish_strict.
    let rewrite_error = strict_stream.finish_strict::<&str>(|_| Ok("beta".to_owned()));
    assert_eq!(rewrite_error, Err(StrictUtf8StreamError::PrefixRewritten));

    // Negative: decoder failure surfaces wrapped in StrictUtf8StreamError::Decode.
    let decode_error = strict_stream.finish_strict::<&str>(|_| Err("broken vocab"));
    assert_eq!(
        decode_error,
        Err(StrictUtf8StreamError::Decode("broken vocab"))
    );

    // Positive: monotonic extension succeeds and clears pending tokens.
    let extended_suffix = strict_stream.finish_strict::<&str>(|_| Ok("alpha beta".to_owned()));
    assert_eq!(extended_suffix, Ok(Some("beta".to_owned())));
    assert!(!strict_stream.has_pending_tokens());
}

#[test]
fn should_flush_strict_stream_at_pending_window_boundary() {
    // Boundary: 4th consecutive incomplete token triggers strict full-history fallback.
    let mut strict_stream = IncrementalUtf8TokenStream::default();
    assert_eq!(
        strict_stream.push_token_strict::<&str>(1, |_| Ok("hi ".to_owned())),
        Ok(Some("hi ".to_owned()))
    );
    for pending_token_id in 2..=4 {
        assert_eq!(
            strict_stream
                .push_token_strict::<&str>(pending_token_id, |_| Ok("\u{FFFD}".to_owned())),
            Ok(None)
        );
    }
    let window_flush = strict_stream.push_token_strict::<&str>(5, |token_ids| {
        if token_ids.len() == 4 {
            Ok("\u{FFFD}".to_owned())
        } else {
            Ok("hi \u{FFFD}".to_owned())
        }
    });
    assert_eq!(window_flush, Ok(Some("\u{FFFD}".to_owned())));
    assert!(!strict_stream.has_pending_tokens());

    // Negative boundary: 4th pending token fails if full-history fallback rewrites emitted text.
    let mut rewritten_stream = IncrementalUtf8TokenStream::default();
    assert_eq!(
        rewritten_stream.push_token_strict::<&str>(1, |_| Ok("hi ".to_owned())),
        Ok(Some("hi ".to_owned()))
    );
    for pending_token_id in 2..=4 {
        assert_eq!(
            rewritten_stream
                .push_token_strict::<&str>(pending_token_id, |_| Ok("\u{FFFD}".to_owned())),
            Ok(None)
        );
    }
    let window_rewrite = rewritten_stream.push_token_strict::<&str>(5, |token_ids| {
        if token_ids.len() == 4 {
            Ok("\u{FFFD}".to_owned())
        } else {
            Ok("rewritten".to_owned())
        }
    });
    assert_eq!(window_rewrite, Err(StrictUtf8StreamError::PrefixRewritten));
}
